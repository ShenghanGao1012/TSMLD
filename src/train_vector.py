_FINANCIAL_SAMPLING = {
    "ff48": {
        "SMLD": {"sigma_max_mkt": 3.0, "step_size_mkt": 2.0e-6, "step_size_res": 1.0e-8},
        "TSMLD": {"sigma_max_mkt": 3.3, "step_size_mkt": 2.5e-6, "step_size_res": 1.0e-8},
        "sigma_max_res": 1.0,
        "sigma_max_res_per_class": [0.75, 0.90, 1.40],
    },
    "ff100": {
        "SMLD": {"sigma_max_mkt": 3.0, "step_size_mkt": 2.0e-6, "step_size_res": 5.0e-9},
        "TSMLD": {"sigma_max_mkt": 3.0, "step_size_mkt": 2.0e-6, "step_size_res": 5.0e-9},
        "sigma_max_res": 1.0,
        "sigma_max_res_per_class": [0.75, 0.90, 1.40],
    },
}

"""
Training script for TSMLD / TNSBG on vector (non-image) datasets.

Supports UCI HAR (561-d) and UCI ISOLET (617-d).

Algorithm is identical to the image experiments (TSNG paper):
  - Dual-head network: primary head learns log-score, auxiliary head learns q-log-score
  - Unconditional prediction: network predicts ψ_q(ε) (noise-level-independent)
    Score = ψ_q(ε) / σ
  - Tsallis importance weights estimated from dual-head projections
  - 3-phase warmup for Tsallis weights: delay → linear warmup → full Tsallis

The only difference from image experiments is the architecture (MLPScoreNet
instead of RefineNet) and the (B,D) tensor shape.

Usage:
    python train_vector.py --config ../configs/uci_isolet_tsmld.yaml
    python train_vector.py --config ../configs/uci_har_tsmld.yaml
"""

import argparse
import json
import math
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn

import sys
sys.path.insert(0, str(Path(__file__).parent))

from models_mlp import MLPScoreNet, TwoTowerScoreNet
from noise_generators import TsallisGaussianNoiseGenerator, TsallisGaussianBatchSampler
from data_loader import get_uci_data_loaders, InfiniteDataLoader

try:
    from torch.utils.tensorboard import SummaryWriter
    _HAS_TB = True
except ImportError:
    _HAS_TB = False

def _unconditional_psi(
    x_noisy: torch.Tensor,
    x_clean: torch.Tensor,
    sigma: torch.Tensor,
    q: Union[float, torch.Tensor],
    eps: float = 1e-12,
) -> torch.Tensor:
    """
    Unconditional log-score teaching target ψ_q(ε):

        ψ_q(ε_i) = -2ε_i / [(3-q) + (q-1)ε_i²]

    where ε = Δ/σ, Δ = x_noisy - x_clean  (element-wise).

    Args:
        x_noisy, x_clean: (B, D)
        sigma: (B,)
        q: scalar float or (B,) tensor

    Returns:
        ψ_q(ε): (B, D)
    """
    B = x_noisy.shape[0]
    diff = x_noisy - x_clean                         
    sigma_e = sigma.view(B, 1)                        
    eps_vec = diff / (sigma_e + eps)                  
    eps_sq  = eps_vec ** 2

    if isinstance(q, (int, float)):
        q_e = q
    else:
        q_e = q.view(B, 1)                            

    denom = (3.0 - q_e) + (q_e - 1.0) * eps_sq + eps
    return -2.0 * eps_vec / denom                     

def _unconditional_psi_qlog(
    x_noisy: torch.Tensor,
    x_clean: torch.Tensor,
    sigma: torch.Tensor,
    q: Union[float, torch.Tensor],
    eps: float = 1e-12,
) -> torch.Tensor:
    """
    Unconditional q-log-score teaching target ψ_q^(q)(ε):

        ψ_q^(q)(ε_i) = -2ε_i / (3-q)

    Linear in ε; no ε² term.

    Args: same as _unconditional_psi

    Returns:
        ψ_q^(q)(ε): (B, D)
    """
    B = x_noisy.shape[0]
    diff  = x_noisy - x_clean
    sigma_e = sigma.view(B, 1) + eps
    eps_vec = diff / sigma_e

    if isinstance(q, (int, float)):
        denom = (3.0 - q) + eps
    else:
        denom = (3.0 - q.view(B, 1)) + eps

    return -2.0 * eps_vec / denom                     

def _smld_teaching_score(
    x_noisy: torch.Tensor,
    x_clean: torch.Tensor,
    sigma: torch.Tensor,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Gaussian (SMLD) score: -Δ/σ²  (B, D)"""
    diff = x_noisy - x_clean
    sig_sq = (sigma ** 2).view(sigma.shape[0], 1) + eps
    return -diff / sig_sq

def _q_schedule(
    sigma: torch.Tensor,
    sigma_min: float,
    sigma_max: float,
    lambda_param: float = 0.6,
    kappa: float = 0.9,
    eps: float = 1e-12,
) -> torch.Tensor:
    norm = (sigma_max - sigma) / (sigma_max - sigma_min + eps)
    return 1.0 + lambda_param * torch.pow(norm.clamp(0.0, 1.0), kappa)

def _compute_tsallis_weights(
    psi_log: torch.Tensor,
    psi_qlog: torch.Tensor,
    x_noisy: torch.Tensor,
    x_clean: torch.Tensor,
    sigma: torch.Tensor,
    q: Union[float, torch.Tensor],
    log_clip: Tuple[float, float] = (-10.0, 10.0),
    eps: float = 1e-12,
) -> torch.Tensor:
    """
    Estimate Tsallis importance weights α_i from dual-head ψ-predictions.

    Procedure (mirrors DualHeadTSMLDLoss.compute_tsallis_weights but for
    (B, D) vector tensors and unconditional ψ inputs):

    Step 1 – convert ψ to score form: s = ψ / σ (stop-gradient)
    Step 2 – estimate p̂_θ^{1-q} via projection:
                p̂_θ^{1-q} = <s^(q), s^log> / (‖s^log‖² + ε)
    Step 3 – compute Tsallis kernel log-density:
                log k = (1/(1-q)) × log[1 + (q-1)/(3-q) × ‖Δ‖²/σ²]
    Step 4 – unnormalized log weight:
                log w̃_i = (1-q)·log k - log p̂_θ^{1-q}
    Step 5 – clip + stable softmax → α (stop-gradient)

    Args:
        psi_log, psi_qlog: unconditional network outputs (B, D), stop-grad applied inside
        x_noisy, x_clean: (B, D)
        sigma: (B,)
        q: scalar or (B,) per-sample q
        log_clip: (min, max) for log-weight clipping

    Returns:
        α: (B,) normalised Tsallis weights, summing to 1, stop-grad
    """
    B = psi_log.shape[0]
    sigma_e = sigma.view(B, 1) + eps                  

    s_log_d = (psi_log.detach()  / sigma_e)           
    s_q_d   = (psi_qlog.detach() / sigma_e)           

    inner    = (s_q_d * s_log_d).sum(dim=1)           
    norm_sq  = (s_log_d ** 2).sum(dim=1) + eps        
    p_hat    = (inner / norm_sq).clamp(min=eps)        
    log_p    = torch.log(p_hat)                        

    diff      = x_noisy - x_clean                      
    diff_sq_s = (diff ** 2).sum(dim=1)                 
    sig_sq    = sigma ** 2 + eps                       

    if isinstance(q, (int, float)):
        q_b = torch.full((B,), q, device=sigma.device, dtype=sigma.dtype)
    else:
        q_b = q                                        

    ratio   = (q_b - 1.0) / (3.0 - q_b + eps)        
    log_arg = (1.0 + ratio * diff_sq_s / sig_sq).clamp(min=eps)  
    log_k   = torch.log(log_arg) / (1.0 - q_b + eps) 

    log_w = (1.0 - q_b) * log_k - log_p              
    log_w = log_w.clamp(log_clip[0], log_clip[1])

    log_w  = log_w - log_w.max()
    exp_w  = torch.exp(log_w)
    alpha  = exp_w / (exp_w.sum() + eps)              

    return alpha.detach()

def _dual_head_loss(
    psi_log: torch.Tensor,
    psi_qlog: torch.Tensor,
    x_noisy: torch.Tensor,
    x_clean: torch.Tensor,
    sigma: torch.Tensor,
    q: Union[float, torch.Tensor],
    warmup_factor: float,
    lambda_q: float,
    loss_weight_fn,
    log_clip: Tuple[float, float] = (-10.0, 10.0),
    eps: float = 1e-12,
    dim_weights: Optional[torch.Tensor] = None,
    mkt_mask: Optional[torch.Tensor] = None,
    n_channels: Optional[int] = None,
    window_len: Optional[int] = None,
    q_weight: Optional[float] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Full dual-head TSMLD loss for vector data.

    Network predicts unconditional ψ̂ (B, D); scores = ψ̂ / σ.

    Teaching targets in unconditional form:
      ψ_q^log (ε_i) = -2ε_i / [(3-q) + (q-1)ε_i²]
      ψ_q^(q) (ε_i) = -2ε_i / (3-q)           [linear in ε, easier to match]

    Loss:
      L = Σ_i α_i · λ(σ_i) · ℓ_i^log
        + λ_q · mean_i [ λ(σ_i) · ℓ_i^(q) ]

    where:
      ℓ_i^log = 0.5 · ‖ψ̂_i^log/σ - ψ_q^log(ε_i)/σ‖²  (score-space error, summed over D)
      ℓ_i^(q) = 0.5 · ‖ψ̂_i^(q)/σ - ψ_q^(q)(ε_i)/σ‖²

    The α_i blend smoothly from uniform (warmup_factor=0) to Tsallis (warmup_factor=1).

    Returns:
        loss scalar, dict of component metrics
    """
    B = psi_log.shape[0]
    sigma_e = sigma.view(B, 1) + eps                  

    target_psi_log  = _unconditional_psi(x_noisy, x_clean, sigma, q, eps)
    target_psi_qlog = _unconditional_psi_qlog(x_noisy, x_clean, sigma, q, eps)

    if mkt_mask is not None and n_channels is not None and window_len is not None:
        B_t = target_psi_log.shape[0]
        res_mask = ~mkt_mask
        def _proj_residual_target(t: torch.Tensor) -> torch.Tensor:
            t_res = t[:, res_mask].view(B_t, window_len, n_channels - 1)
            t_res = t_res - t_res.mean(dim=-1, keepdim=True)
            out = t.clone()
            out[:, res_mask] = t_res.view(B_t, -1)
            return out
        target_psi_log  = _proj_residual_target(target_psi_log)
        target_psi_qlog = _proj_residual_target(target_psi_qlog)

    err_log  = (psi_log  - target_psi_log)  / sigma_e  
    err_qlog = (psi_qlog - target_psi_qlog) / sigma_e  

    if mkt_mask is not None:

        res_mask = ~mkt_mask
        loss_log_per  = 0.5 * (
            (err_log[:,  mkt_mask] ** 2).mean(dim=1) +
            (err_log[:,  res_mask] ** 2).mean(dim=1)
        )
        loss_qlog_per = 0.5 * (
            (err_qlog[:,  mkt_mask] ** 2).mean(dim=1) +
            (err_qlog[:,  res_mask] ** 2).mean(dim=1)
        )
    elif dim_weights is not None:

        dw_mkt_mask = (torch.abs(dim_weights[0] - 1.0) > 1e-6)  
        w_mkt       = dim_weights[0, dw_mkt_mask][0].item()
        loss_log_per  = 0.5 * (
            w_mkt * (err_log[:,  dw_mkt_mask] ** 2).mean(dim=1) +
                    (err_log[:, ~dw_mkt_mask] ** 2).mean(dim=1)
        )
        loss_qlog_per = 0.5 * (
            w_mkt * (err_qlog[:,  dw_mkt_mask] ** 2).mean(dim=1) +
                    (err_qlog[:, ~dw_mkt_mask] ** 2).mean(dim=1)
        )
    else:
        loss_log_per  = 0.5 * (err_log  ** 2).mean(dim=1)   
        loss_qlog_per = 0.5 * (err_qlog ** 2).mean(dim=1)   

    w = loss_weight_fn(sigma)                           

    q_for_weight = q if q_weight is None else q_weight
    alpha_tsallis = _compute_tsallis_weights(
        psi_log, psi_qlog, x_noisy, x_clean, sigma, q_for_weight, log_clip, eps
    )                                                   

    alpha_uniform = torch.full_like(alpha_tsallis, 1.0 / B)
    alpha = warmup_factor * alpha_tsallis + (1.0 - warmup_factor) * alpha_uniform

    loss_log_weighted = (alpha * w * loss_log_per).sum()

    loss_qlog_weighted = lambda_q * (w * loss_qlog_per).mean()

    loss = loss_log_weighted + loss_qlog_weighted

    out = {
        'loss_log':         loss_log_weighted.item(),
        'loss_qlog':        (w * loss_qlog_per).mean().item(),
        'loss_qlog_scaled': loss_qlog_weighted.item(),
        'warmup_factor':    warmup_factor,
        'alpha_max':        alpha.max().item(),
    }

    _diag_mask = None
    if mkt_mask is not None:
        _diag_mask = mkt_mask
    elif dim_weights is not None:
        _diag_mask = (torch.abs(dim_weights[0] - 1.0) > 1e-6)
    if _diag_mask is not None:
        out['score_err_mkt']   = (err_log[:, _diag_mask]  ** 2).mean().item()
        out['score_err_resid'] = (err_log[:, ~_diag_mask] ** 2).mean().item()
    return loss, out

def _single_head_loss(
    psi_or_score: torch.Tensor,
    x_noisy: torch.Tensor,
    x_clean: torch.Tensor,
    sigma: torch.Tensor,
    q: Union[float, torch.Tensor],
    algorithm: str,
    prediction_target: str,
    loss_weight_fn,
    eps: float = 1e-12,
    dim_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Single-head loss for SMLD or TSMLD/TNSBG (no importance weighting)."""
    B = psi_or_score.shape[0]
    sigma_e = sigma.view(B, 1) + eps

    if algorithm == 'SMLD':
        target = _smld_teaching_score(x_noisy, x_clean, sigma, eps)
        if prediction_target == 'unconditional':
            pred_score = psi_or_score / sigma_e
        else:
            pred_score = psi_or_score
        err = pred_score - target
    else:

        target_psi = _unconditional_psi(x_noisy, x_clean, sigma, q, eps)
        if prediction_target == 'unconditional':
            pred_score = psi_or_score / sigma_e
            target     = target_psi  / sigma_e
        else:
            target     = target_psi / sigma_e
            pred_score = psi_or_score
        err = pred_score - target

    if dim_weights is not None:
        mkt_mask = (torch.abs(dim_weights[0] - 1.0) > 1e-6)
        w_mkt    = dim_weights[0, mkt_mask][0].item()
        per_sample = 0.5 * (
            w_mkt * (err[:,  mkt_mask] ** 2).mean(dim=1) +
                    (err[:, ~mkt_mask] ** 2).mean(dim=1)
        )
    else:
        per_sample = 0.5 * (err ** 2).mean(dim=1)                
    w = loss_weight_fn(sigma)
    return (w * per_sample).mean()

class EMAModel:
    def __init__(self, model: nn.Module, decay: float = 0.9999):
        self.model  = model
        self.decay  = decay
        self.shadow: Dict[str, torch.Tensor] = {}
        self.backup: Dict[str, torch.Tensor] = {}
        self.ready  = False
        for name, p in model.named_parameters():
            if p.requires_grad:
                self.shadow[name] = p.data.clone()

    def update(self):
        for name, p in self.model.named_parameters():
            if p.requires_grad:
                self.shadow[name] = (1 - self.decay) * p.data + self.decay * self.shadow[name]

    def apply_shadow(self):
        for name, p in self.model.named_parameters():
            if p.requires_grad:
                self.backup[name] = p.data.clone()
                p.data = self.shadow[name].clone()

    def restore(self):
        for name, p in self.model.named_parameters():
            if p.requires_grad:
                p.data = self.backup[name].clone()
        self.backup = {}

def _orth_project_residual(x: torch.Tensor, n_channels: int, window_len: int) -> torch.Tensor:
    """
    Remove cross-sectional mean from residual channels (channels 1..K-1) at every time step.
    Keeps x in the orthogonal complement of the market mode: (1/K)Σ_k ε_{t,k} = 0.
    Shape: (B, window_len * n_channels) — channel 0 is the market factor.
    """
    B    = x.shape[0]
    x_3d = x.view(B, window_len, n_channels)
    x_e  = x_3d[:, :, 1:]                                   
    x_e  = x_e - x_e.mean(dim=-1, keepdim=True)             
    return torch.cat([x_3d[:, :, :1], x_e], dim=-1).view(B, -1)

class VectorTrainer:
    """Trainer for TSMLD / TNSBG on 1-D vector datasets."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        _ds = cfg.get("data", {}).get("dataset", "")
        if _ds in _FINANCIAL_SAMPLING:
            _alg = cfg.get("noise", {}).get("algorithm", "SMLD").upper()
            _fin = _FINANCIAL_SAMPLING[_ds]
            _fin_alg = _fin.get("TSMLD" if _alg == "TSMLD" else "SMLD")
            _sp = cfg.setdefault("sampling", {})
            _sp["step_size_mkt"] = _fin_alg["step_size_mkt"]
            _sp["step_size_res"] = _fin_alg["step_size_res"]
            _sp["sigma_max_mkt"] = _fin_alg["sigma_max_mkt"]
            _sp["sigma_max_res"] = _fin["sigma_max_res"]
            _sp["sigma_max_res_per_class"] = _fin["sigma_max_res_per_class"]
        self.device = torch.device(
            cfg.get('device', 'cuda' if torch.cuda.is_available() else 'cpu')
        )
        self._set_seed(cfg.get('seed', 42))

        run_name = cfg.get('run_name') or self._build_run_name()
        runs_root = Path(cfg.get('runs_root', './training_runs'))
        run_dir   = runs_root / run_name
        run_dir.mkdir(parents=True, exist_ok=True)
        self.run_dir    = run_dir
        self.ckpt_dir   = run_dir / 'checkpoints'; self.ckpt_dir.mkdir(exist_ok=True)
        self.log_dir    = run_dir / 'logs';        self.log_dir.mkdir(exist_ok=True)
        self.sample_dir = run_dir / 'samples';     self.sample_dir.mkdir(exist_ok=True)
        print(f"Run directory: {run_dir}")

        dataset_name = cfg['data']['dataset']
        data_dir     = cfg['data']['data_dir']
        batch_size   = cfg['training']['batch_size']
        dc = cfg['data']
        self.train_loader, self.test_loader = get_uci_data_loaders(
            dataset_name, data_dir, batch_size=batch_size,
            drop_spike_features=dc.get('drop_spike_features', False),
            spike_threshold=dc.get('spike_threshold', 0.5),
            corrupt_suffix=dc.get('corrupt_suffix', None),
        )

        tc = cfg.get('training', {})
        if tc.get('balanced_class_sampling', False):
            ds = self.train_loader.dataset
            y_all = (ds.y.numpy() if hasattr(ds, 'y') else
                     ds.tensors[1].numpy())
            counts = np.bincount(y_all, minlength=int(y_all.max()) + 1).astype(float)
            weights = 1.0 / counts[y_all]
            sampler = torch.utils.data.WeightedRandomSampler(
                torch.from_numpy(weights).double(), num_samples=len(weights), replacement=True)
            self.train_loader = torch.utils.data.DataLoader(
                self.train_loader.dataset, batch_size=batch_size, sampler=sampler)
            print(f"  Balanced class sampling: class counts {counts.astype(int).tolist()}"
                  f" -> equal effective weight per class")

        self.infinite_loader = InfiniteDataLoader(self.train_loader)

        sample_x, _ = next(iter(self.train_loader))
        self.input_dim = sample_x.shape[1]
        print(f"Dataset: {dataset_name}, input_dim={self.input_dim}, "
              f"train={len(self.train_loader.dataset)}, "
              f"test={len(self.test_loader.dataset)}")

        if dc.get('market_factor', False) and dataset_name in ('ff48', 'ff100'):
            L       = dc.get('window_len', 21)
            n_assets = dc.get('n_assets', 48)
            expected = L * (n_assets + 1)
            if self.input_dim != expected:
                raise RuntimeError(
                    f"market_factor=true in yaml but data has input_dim={self.input_dim} "
                    f"(expected {expected} = {L}×{n_assets+1}).\n"
                    f"Re-run:  python prepare_{dataset_name}.py --data_dir {dc.get('data_dir', './data')}"
                )

        self.dim_weights: Optional[torch.Tensor] = None
        if dc.get('market_factor', False) and dataset_name in ('ff48', 'ff100'):
            L_w      = dc.get('window_len', 21)
            n_assets = dc.get('n_assets', 48)
            n_ch     = n_assets + 1                          
            tc_cfg   = cfg.get('training', {})
            if 'mkt_loss_weight' in tc_cfg:
                w_mkt = float(tc_cfg['mkt_loss_weight'])     
            else:
                c_mkt = dc.get('c_mkt') or float(np.sqrt(n_assets))
                w_mkt = float(c_mkt) ** 2                    
            weights  = np.ones(self.input_dim, dtype=np.float32)
            for j in range(L_w):
                weights[j * n_ch] = w_mkt                   
            self.dim_weights = (
                torch.from_numpy(weights).unsqueeze(0).to(self.device)  
            )
            mkt_block_share = 100 * w_mkt / (w_mkt + 1.0)
            print(f"  Market-factor loss weights: w_mkt={w_mkt:.2f} "
                  f"(block ratio mkt:resid = {w_mkt:.2f}:1.00, "
                  f"market block share={mkt_block_share:.1f}%) "
                  f"at {L_w} positions; w_resid=1.0 at {self.input_dim - L_w} positions")

        self.sigmas = self._make_sigma_schedule()

        self.model = self._build_model()
        self.model.to(self.device)
        total = sum(p.numel() for p in self.model.parameters())
        mc    = cfg['model']
        dual  = mc.get('dual_head', True)
        ptarget = mc.get('prediction_target', 'unconditional')
        model_cls = type(self.model).__name__
        print(f"Model: {model_cls}  params={total:,}  "
              f"dual_head={dual}  prediction_target={ptarget}  "
              f"class_cond={mc.get('class_cond', False)}")

        self._two_tower = mc.get('two_tower', False)
        if self._two_tower:
            self.dim_weights  = None
            self._window_len  = cfg['data'].get('window_len', 21)
            self._n_channels  = self.input_dim // self._window_len
            tc_tmp = cfg.get('training', {})
            self._orth_noise    = tc_tmp.get('orth_project_noise',    True)
            self._orth_langevin = tc_tmp.get('orth_project_langevin', True)

            mkt_pos = [j * self._n_channels for j in range(self._window_len)]
            self._mkt_mask_tensor = torch.zeros(self.input_dim, dtype=torch.bool,
                                                device=self.device)
            self._mkt_mask_tensor[mkt_pos] = True
            print(f"  Two-tower: market={self.model.dim_m}d  "
                  f"residual={self.model.dim_e}d  "
                  f"orth_project={mc.get('orth_project', True)}  "
                  f"orth_noise={self._orth_noise}  "
                  f"orth_langevin={self._orth_langevin}")
        else:
            self._mkt_mask_tensor = None
            self._orth_noise = self._orth_langevin = False

        self.ema = (EMAModel(self.model, mc.get('ema_decay', 0.9999))
                    if mc.get('use_ema', True) else None)

        tc = cfg['training']
        self.optim = torch.optim.Adam(
            self.model.parameters(),
            lr=tc.get('learning_rate', 2e-4),
            weight_decay=tc.get('weight_decay', 0.0),
            betas=(tc.get('adam_beta1', 0.9), tc.get('adam_beta2', 0.999)),
            eps=tc.get('adam_eps', 1e-8),
        )
        self.scheduler = self._build_scheduler()

        self.loss_weight_fn = self._build_loss_weight_fn()

        self.noise_gen     = TsallisGaussianNoiseGenerator()
        self.noise_sampler = TsallisGaussianBatchSampler(self.noise_gen)

        self.use_amp = self.device.type == 'cuda'
        if self.use_amp:
            self.scaler = torch.amp.GradScaler('cuda')

        if _HAS_TB:
            self.writer = SummaryWriter(str(self.log_dir))
        else:
            self.writer = None

        self.global_step = 0
        self.epoch       = 0
        self._init_csv()

        with open(run_dir / 'config.json', 'w') as f:
            json.dump(cfg, f, indent=2)

        X_real_list, y_real_list = [], []
        for xb, yb in self.test_loader:
            X_real_list.append(xb.numpy())
            y_real_list.append(yb.numpy())
        self.X_real_np = np.concatenate(X_real_list, axis=0)   
        self.y_real_np = np.concatenate(y_real_list, axis=0)   

        X_tr_list, y_tr_list = [], []
        for xb, yb in self.train_loader:
            X_tr_list.append(xb.numpy())
            y_tr_list.append(yb.numpy())
        self.X_train_np = np.concatenate(X_tr_list, axis=0)    
        self.y_train_np = np.concatenate(y_tr_list, axis=0)    

        Xt = torch.from_numpy(self.X_train_np).to(self.device)
        self._train_sq = (Xt ** 2).sum(1)   
        self._Xt_gpu   = Xt

        self.num_classes = int(self.y_train_np.max()) + 1

        dc = cfg['data']
        self._task = dc.get('task', 'classification')

        mc = cfg['model']
        self._class_cond = mc.get('class_cond', False)
        if self._class_cond:
            counts = np.bincount(self.y_train_np, minlength=self.num_classes).astype(np.float32)
            self.class_prior = counts / counts.sum()   
        else:
            self.class_prior = None

        self._init_eval_csv()

    def _set_seed(self, seed: int):
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)

    def _build_run_name(self) -> str:
        ts  = datetime.now().strftime("%Y%m%d-%H%M%S")
        ds  = self.cfg['data']['dataset']
        alg = self.cfg['noise']['algorithm'].lower()
        q0  = self.cfg['noise'].get('q0', 1.0)
        return f"{ts}_{ds}_{alg}_q{q0:.3f}_seed{self.cfg.get('seed', 42)}"

    def _make_sigma_schedule(self) -> torch.Tensor:
        nc = self.cfg['noise']
        logs = np.linspace(
            math.log(nc['sigma_max']),
            math.log(nc['sigma_min']),
            nc['num_levels']
        )
        return torch.tensor(np.exp(logs), dtype=torch.float32, device=self.device)

    def _build_model(self):
        mc = self.cfg['model']
        dc = self.cfg['data']

        if mc.get('two_tower', False):
            window_len = dc.get('window_len', 21)
            n_channels = self.input_dim // window_len
            return TwoTowerScoreNet(
                input_dim      = self.input_dim,
                n_channels     = n_channels,
                window_len     = window_len,
                hidden_dim_m   = mc.get('hidden_dim_m', 256),
                num_layers_m   = mc.get('num_layers_m', 4),
                hidden_dim_e   = mc.get('hidden_dim', 1024),
                num_layers_e   = mc.get('num_layers', 6),
                num_levels     = self.cfg['noise']['num_levels'],
                dropout        = mc.get('dropout', 0.1),
                dual_head      = mc.get('dual_head', True),
                dual_head_mode = mc.get('dual_head_mode', 'vector'),
                prediction_target = mc.get('prediction_target', 'unconditional'),
                class_cond     = mc.get('class_cond', False),
                num_classes    = mc.get('num_classes', 0),
                orth_project   = mc.get('orth_project', True),
            )

        mkt_positions = None
        if mc.get('split_heads', False) and self.dim_weights is not None:
            mkt_mask = (torch.abs(self.dim_weights[0] - 1.0) > 1e-6).cpu().numpy()
            mkt_positions = list(int(i) for i in np.where(mkt_mask)[0])
        return MLPScoreNet(
            input_dim=self.input_dim,
            hidden_dim=mc.get('hidden_dim', 512),
            num_layers=mc.get('num_layers', 6),
            num_levels=self.cfg['noise']['num_levels'],
            dropout=mc.get('dropout', 0.1),
            dual_head=mc.get('dual_head', True),
            dual_head_mode=mc.get('dual_head_mode', 'vector'),
            prediction_target=mc.get('prediction_target', 'unconditional'),
            noise_cond=mc.get('noise_cond', False),
            mkt_positions=mkt_positions,
            class_cond=mc.get('class_cond', False),
            num_classes=mc.get('num_classes', 0),
        )

    def _build_scheduler(self):
        tc          = self.cfg['training']
        total_steps = tc.get('num_steps', 100_000)

        def lr_lambda(step):
            progress = step / max(total_steps, 1)
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

        return torch.optim.lr_scheduler.LambdaLR(self.optim, lr_lambda)

    def _build_loss_weight_fn(self):
        wtype = self.cfg['training'].get('loss_weight_type', 'sigma_squared')
        if wtype == 'sigma_squared':
            return lambda s: s ** 2
        elif wtype == 'sigma_inverse_squared':
            return lambda s: 1.0 / (s ** 2 + 1e-12)
        elif wtype == 'sigma_linear':
            return lambda s: s
        elif wtype in ('constant', 'none'):
            return lambda s: torch.ones_like(s)
        else:
            raise ValueError(f"Unknown loss_weight_type: {wtype}")

    def _tsallis_warmup_factor(self) -> float:
        """
        Compute warmup factor in [0, 1] for Tsallis weight blending.
          0.0 = pure uniform weights  (start of training)
          1.0 = full Tsallis weights  (after warmup complete)
        Three phases:
          [0, delay)          -> 0.0   (pure uniform, stabilise early training)
          [delay, delay+wu)   -> linear ramp 0->1
          [delay+wu, inf)     -> 1.0
        Set disable_tsallis_weight: true to always use uniform (ablation).
        """
        tc = self.cfg['training']
        if tc.get('disable_tsallis_weight', False):
            return 0.0
        delay = tc.get('tsallis_weight_delay_steps', 0)
        wu    = tc.get('tsallis_weight_warmup_steps', 10000)
        step  = self.global_step

        if step < delay:
            return 0.0
        if step < delay + wu:
            return float(step - delay) / float(max(wu, 1))
        return 1.0

    def _init_csv(self):
        dual = self.cfg['model'].get('dual_head', True)
        self.csv_path = self.log_dir / 'training_log.csv'
        headers = ['step', 'epoch', 'loss', 'lr', 'sigma_mean', 'q_mean']
        if dual:
            headers += ['loss_log', 'loss_qlog', 'loss_qlog_scaled',
                        'warmup_factor', 'alpha_max']
        headers.append('timestamp')
        with open(self.csv_path, 'w') as f:
            f.write(','.join(headers) + '\n')

    def _log_csv(self, metrics: dict):
        dual = self.cfg['model'].get('dual_head', True)
        row = [
            str(self.global_step), str(self.epoch),
            f"{metrics['loss']:.8e}", f"{metrics['lr']:.8e}",
            f"{metrics['sigma_mean']:.6f}",
            f"{metrics.get('q_mean', float('nan')):.6f}",
        ]
        if dual:
            row += [
                f"{metrics.get('loss_log', float('nan')):.8e}",
                f"{metrics.get('loss_qlog', float('nan')):.8e}",
                f"{metrics.get('loss_qlog_scaled', float('nan')):.8e}",
                f"{metrics.get('warmup_factor', 0.0):.6f}",
                f"{metrics.get('alpha_max', float('nan')):.6f}",
            ]
        row.append(datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
        with open(self.csv_path, 'a') as f:
            f.write(','.join(row) + '\n')

    def train_step(self) -> Dict[str, float]:
        self.model.train()
        nc  = self.cfg['noise']
        tc  = self.cfg['training']
        mc  = self.cfg['model']
        alg = nc['algorithm'].upper()
        dual       = mc.get('dual_head', True)
        ptarget    = mc.get('prediction_target', 'unconditional')
        lambda_q   = tc.get('lambda_q', 0.05)
        log_clip   = (
            tc.get('log_weight_clip_min', -10.0),
            tc.get('log_weight_clip_max',  10.0),
        )

        batch     = next(self.infinite_loader)
        x_clean   = batch[0].to(self.device)             
        class_idx = batch[1].to(self.device) if self._class_cond else None
        B         = x_clean.shape[0]

        level_idx = torch.randint(0, len(self.sigmas), (B,), device=self.device)
        sigma     = self.sigmas[level_idx]             

        if alg == 'SMLD':
            q_val  = 1.0
            q_step = 1.0
        elif alg == 'TSMLD':
            q_val  = nc['q0']
            q_step = q_val
        else:  
            q_vec  = _q_schedule(
                sigma, nc['sigma_min'], nc['sigma_max'],
                nc.get('lambda_param', 0.6), nc.get('kappa', 0.9)
            )
            q_val  = q_vec           
            q_step = q_vec.mean().item()

        if alg == 'SMLD':
            noise = torch.randn(B, self.input_dim,
                                device=self.device, dtype=x_clean.dtype)
        elif alg == 'TSMLD':
            noise = self.noise_sampler.sample_batch(
                batch_size=B, shape=(self.input_dim,),
                q=q_val, device=self.device, dtype=x_clean.dtype,
            )
        else:  
            noise = self.noise_sampler.sample_batch(
                batch_size=B, shape=(self.input_dim,),
                q=q_val, device=self.device, dtype=x_clean.dtype,
            )

        if self._orth_noise:
            noise = _orth_project_residual(noise, self._n_channels, self._window_len)

        x_noisy = x_clean + sigma.unsqueeze(1) * noise  

        warmup_factor = self._tsallis_warmup_factor() if dual else 0.0

        q_weight_cfg = nc.get('q_weight', None)

        def forward_and_loss():
            model_out = self.model(x_noisy, level_idx, class_idx)

            if dual:
                psi_log, psi_qlog = model_out              
                loss, comps = _dual_head_loss(
                    psi_log, psi_qlog,
                    x_noisy, x_clean, sigma,
                    q_val, warmup_factor, lambda_q,
                    self.loss_weight_fn, log_clip,
                    dim_weights=self.dim_weights,
                    mkt_mask=self._mkt_mask_tensor,
                    n_channels=self._n_channels if self._two_tower else None,
                    window_len=self._window_len  if self._two_tower else None,
                    q_weight=q_weight_cfg,
                )
                return loss, comps
            else:

                psi = model_out
                loss = _single_head_loss(
                    psi, x_noisy, x_clean, sigma,
                    q_val, alg, ptarget, self.loss_weight_fn,
                    dim_weights=self.dim_weights,
                )
                return loss, {}

        if self.use_amp:
            with torch.amp.autocast('cuda'):
                loss, comps = forward_and_loss()
            if not torch.isfinite(loss):
                print(f"  [step {self.global_step}] loss={loss.item():.4e} — skipping update")
                return {'loss': float('nan'), 'lr': self.optim.param_groups[0]['lr'],
                        'sigma_mean': float('nan'), 'q_mean': float('nan')}
            self.optim.zero_grad()
            self.scaler.scale(loss).backward()
            grad_clip = tc.get('gradient_clip', 1.0)
            if grad_clip is not None:
                self.scaler.unscale_(self.optim)
                nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip)
            self.scaler.step(self.optim)
            self.scaler.update()
        else:
            loss, comps = forward_and_loss()
            if not torch.isfinite(loss):
                print(f"  [step {self.global_step}] loss={loss.item():.4e} — skipping update")
                return {'loss': float('nan'), 'lr': self.optim.param_groups[0]['lr'],
                        'sigma_mean': float('nan'), 'q_mean': float('nan')}
            self.optim.zero_grad()
            loss.backward()
            grad_clip = tc.get('gradient_clip', 1.0)
            if grad_clip is not None:
                nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip)
            self.optim.step()

        ema_warmup = tc.get('ema_warmup_steps', 10000)
        if self.ema is not None and self.global_step >= ema_warmup:
            if not self.ema.ready:
                for name, p in self.model.named_parameters():
                    if p.requires_grad:
                        self.ema.shadow[name] = p.data.clone()
                self.ema.ready = True
            self.ema.update()

        self.scheduler.step()
        lr = self.optim.param_groups[0]['lr']

        metrics: Dict[str, float] = {
            'loss':       loss.item(),
            'lr':         lr,
            'sigma_mean': sigma.mean().item(),
            'q_mean':     q_step if isinstance(q_step, float) else float(q_step),
        }
        metrics.update(comps)
        return metrics

    @torch.no_grad()
    def sample_vectors(self, num_samples: int = 512, class_prior=None, class_labels=None,
                       verbose_clamp: bool = False):
        """
        Generate samples via annealed Langevin dynamics.
        Uses EMA weights if available.
        Returns (num_samples, D) on CPU.

        Args:
            class_prior:  (C,) array of class probabilities; samples y ~ prior.
            class_labels: (N,) array of exact class labels to condition on.
                          When provided, overrides class_prior and sets
                          num_samples = len(class_labels) automatically.
                          Use for class-matched evaluation (C2ST / TSTR).
        """
        nc  = self.cfg['noise']
        sp  = self.cfg.get('sampling', {})
        mc  = self.cfg['model']
        alg = nc['algorithm'].upper()
        dual    = mc.get('dual_head', True)
        ptarget = mc.get('prediction_target', 'unconditional')

        step_size         = float(sp.get('step_size', 2e-5))
        step_scaling      = sp.get('step_scaling', 'sigma_ratio_squared')
        steps             = int(nc.get('steps_per_level', 100))
        clamp_min         = sp.get('clamp_min', None)
        clamp_max         = sp.get('clamp_max', None)
        clamp_sigma_scale = float(sp.get('clamp_sigma_scale', 0.0))
        sigma_min         = float(nc['sigma_min'])
        sigma_max         = float(nc['sigma_max'])

        _step_mkt = float(sp['step_size_mkt']) if 'step_size_mkt' in sp else None
        _step_res = float(sp['step_size_res']) if 'step_size_res' in sp else None
        _split_eta = (self._two_tower and self._mkt_mask_tensor is not None
                      and (_step_mkt is not None or _step_res is not None))

        _eta_mkt_base = (_step_mkt if _step_mkt is not None else step_size)
        _eta_res_base = (_step_res if _step_res is not None else step_size)

        _sigma_max_mkt = float(sp['sigma_max_mkt']) if 'sigma_max_mkt' in sp else sigma_max
        _sigma_max_res = float(sp['sigma_max_res']) if 'sigma_max_res' in sp else sigma_max
        _sigma_max_res_per_class = sp.get('sigma_max_res_per_class', None)  
        _use_block_sigma = (self._two_tower and self._mkt_mask_tensor is not None
                            and ('sigma_max_mkt' in sp or 'sigma_max_res' in sp
                                 or 'sigma_max_res_per_class' in sp))
        if _use_block_sigma:
            _n_lvl = len(self.sigmas)
            eps_s = 1e-12

            _sigmas_mkt = torch.tensor(
                [_sigma_max_mkt * (sigma_min / (_sigma_max_mkt + eps_s)) ** (l / (_n_lvl - 1))
                 for l in range(_n_lvl)], device=self.device, dtype=torch.float32)

            _sigmas_res = torch.tensor(
                [_sigma_max_res * (sigma_min / (_sigma_max_res + eps_s)) ** (l / (_n_lvl - 1))
                 for l in range(_n_lvl)], device=self.device, dtype=torch.float32)
            if _sigma_max_res_per_class is not None:
                _sigma_max_res_cls_t = torch.tensor(
                    _sigma_max_res_per_class, device=self.device, dtype=torch.float32)

        def _compute_eta(sigma_val: float) -> float:
            """Annealed step size γ – mirrors samplers.py compute_step_size."""
            eps = 1e-12
            if step_scaling == 'sigma_ratio_squared':

                return step_size * (sigma_val / (sigma_min + eps)) ** 2
            elif step_scaling == 'sigma_ratio_linear':
                return step_size * (sigma_val / (sigma_min + eps))
            elif step_scaling == 'sigma_inverse_squared':
                return step_size * ((sigma_max + eps) / (sigma_val + eps)) ** 2
            elif step_scaling == 'sigma_inverse_linear':
                return step_size * ((sigma_max + eps) / (sigma_val + eps))
            elif step_scaling in ('constant', 'none'):
                return step_size
            else:

                return step_size * (sigma_val ** 2)

        def _compute_eta_vec(sig_m: float, sig_r: float) -> torch.Tensor:
            """Per-dimension eta vector: market uses sig_m, residual uses sig_r."""
            eps = 1e-12
            if step_scaling == 'sigma_ratio_squared':
                em = _eta_mkt_base * (sig_m / (sigma_min + eps)) ** 2
                er = _eta_res_base * (sig_r / (sigma_min + eps)) ** 2
            elif step_scaling == 'sigma_ratio_linear':
                em = _eta_mkt_base * (sig_m / (sigma_min + eps))
                er = _eta_res_base * (sig_r / (sigma_min + eps))
            elif step_scaling in ('constant', 'none'):
                em = _eta_mkt_base
                er = _eta_res_base
            else:
                em = _eta_mkt_base * (sig_m ** 2)
                er = _eta_res_base * (sig_r ** 2)
            eta_vec = torch.full((self.input_dim,), er,
                                 device=self.device, dtype=torch.float32)
            eta_vec[self._mkt_mask_tensor] = em
            return eta_vec

        if self.ema is not None and self.ema.ready:
            self.ema.apply_shadow()
        self.model.eval()

        if self._class_cond:
            if class_labels is not None:

                y_np = np.asarray(class_labels, dtype=np.int64)
                num_samples = len(y_np)
                class_t = torch.from_numpy(y_np).long().to(self.device)
            else:
                prior = class_prior if class_prior is not None else self.class_prior
                if prior is not None:
                    p = prior if isinstance(prior, np.ndarray) else np.array(prior)
                    y_np = np.random.choice(len(p), size=num_samples, p=p)
                    class_t = torch.from_numpy(y_np).long().to(self.device)
                else:
                    class_t = None
        else:
            class_t = None

        _use_per_class_sigma_res = (
            _use_block_sigma
            and _sigma_max_res_per_class is not None
            and class_t is not None)
        if _use_per_class_sigma_res:
            sigma_max_res_per_sample = _sigma_max_res_cls_t[class_t]  
        else:
            sigma_max_res_per_sample = None

        if _use_block_sigma:
            x = torch.randn(num_samples, self.input_dim, device=self.device)
            x[:, self._mkt_mask_tensor] *= _sigmas_mkt[0]
            if _use_per_class_sigma_res:
                x[:, ~self._mkt_mask_tensor] *= sigma_max_res_per_sample[:, None]
            else:
                x[:, ~self._mkt_mask_tensor] *= _sigmas_res[0]
        else:
            x = torch.randn(num_samples, self.input_dim,
                            device=self.device) * self.sigmas[0]
        if self._orth_langevin:
            x = _orth_project_residual(x, self._n_channels, self._window_len)

        clamp_stats = []   

        for i, sigma_i in enumerate(self.sigmas):
            sigma_val = sigma_i.item()

            sigma_mkt_val = _sigmas_mkt[i].item() if _use_block_sigma else sigma_val
            if _use_per_class_sigma_res:

                frac = i / (_n_lvl - 1)
                sigma_res_val_s = (sigma_max_res_per_sample ** (1.0 - frac)
                                   * (sigma_min ** frac))          
                sigma_res_val = sigma_res_val_s.mean().item()      
            else:
                sigma_res_val_s = None
                sigma_res_val = _sigmas_res[i].item() if _use_block_sigma else sigma_val

            eta = _compute_eta(sigma_val)
            if _use_per_class_sigma_res:

                eps_e = 1e-12
                if step_scaling == 'sigma_ratio_squared':
                    em2d = _eta_mkt_base * (sigma_mkt_val / (sigma_min + eps_e)) ** 2
                    er2d = _eta_res_base * (sigma_res_val_s / (sigma_min + eps_e)) ** 2
                elif step_scaling == 'sigma_ratio_linear':
                    em2d = _eta_mkt_base * (sigma_mkt_val / (sigma_min + eps_e))
                    er2d = _eta_res_base * (sigma_res_val_s / (sigma_min + eps_e))
                elif step_scaling in ('constant', 'none'):
                    em2d = _eta_mkt_base
                    er2d = torch.full((num_samples,), _eta_res_base,
                                     device=self.device, dtype=torch.float32)
                else:
                    em2d = _eta_mkt_base * (sigma_mkt_val ** 2)
                    er2d = _eta_res_base * (sigma_res_val_s ** 2)
                eta_2d = torch.empty(num_samples, self.input_dim,
                                     device=self.device, dtype=torch.float32)
                eta_2d[:, self._mkt_mask_tensor]  = em2d
                eta_2d[:, ~self._mkt_mask_tensor] = er2d[:, None]
                eta_vec = None
            elif _split_eta:
                eta_2d = None
                eta_vec = _compute_eta_vec(sigma_mkt_val, sigma_res_val)
            elif _use_block_sigma:

                eta_2d = None
                eta_vec = None
                eta = _compute_eta(max(sigma_mkt_val, sigma_res_val))
            else:
                eta_2d = None
                eta_vec = None

            if clamp_min is not None or clamp_max is not None:
                _cmin = (clamp_min - clamp_sigma_scale * sigma_val
                         if clamp_min is not None else None)
                _cmax = (clamp_max + clamp_sigma_scale * sigma_val
                         if clamp_max is not None else None)
            else:
                _cmin, _cmax = None, None

            lvl_clamp_lo = lvl_clamp_hi = lvl_total = 0

            for _ in range(steps):
                lvl_t = torch.full((num_samples,), i,
                                   dtype=torch.long, device=self.device)
                out = self.model(x, lvl_t, class_t)

                if dual and isinstance(out, tuple):
                    psi_hat = out[0]               
                else:
                    psi_hat = out

                if ptarget == 'unconditional':
                    if _use_per_class_sigma_res:
                        score = torch.empty_like(psi_hat)
                        score[:, self._mkt_mask_tensor]  = (
                            psi_hat[:, self._mkt_mask_tensor]  / (sigma_mkt_val + 1e-12))
                        score[:, ~self._mkt_mask_tensor] = (
                            psi_hat[:, ~self._mkt_mask_tensor] / (sigma_res_val_s[:, None] + 1e-12))
                    elif _use_block_sigma:
                        score = torch.empty_like(psi_hat)
                        score[:, self._mkt_mask_tensor]  = (
                            psi_hat[:, self._mkt_mask_tensor]  / (sigma_mkt_val + 1e-12))
                        score[:, ~self._mkt_mask_tensor] = (
                            psi_hat[:, ~self._mkt_mask_tensor] / (sigma_res_val + 1e-12))
                    else:
                        score = psi_hat / (sigma_val + 1e-12)
                else:
                    score = psi_hat

                noise = torch.randn_like(x)
                if self._orth_langevin:
                    noise = _orth_project_residual(noise, self._n_channels, self._window_len)
                if eta_2d is not None:
                    x = x + eta_2d * score + torch.sqrt(2.0 * eta_2d) * noise
                elif eta_vec is not None:
                    x = x + eta_vec * score + torch.sqrt(2.0 * eta_vec) * noise
                else:
                    x = x + eta * score + math.sqrt(2.0 * eta) * noise
                if self._orth_langevin:
                    x = _orth_project_residual(x, self._n_channels, self._window_len)

                if _cmin is not None or _cmax is not None:
                    if _cmin is not None:
                        lvl_clamp_lo += int((x < _cmin).sum().item())
                    if _cmax is not None:
                        lvl_clamp_hi += int((x > _cmax).sum().item())
                    lvl_total += x.numel()
                    x = x.clamp(
                        min=_cmin if _cmin is not None else -1e9,
                        max=_cmax if _cmax is not None else  1e9,
                    )

            if _cmin is not None or _cmax is not None:
                clamp_stats.append((sigma_val, lvl_clamp_lo, lvl_clamp_hi, lvl_total))

        if clamp_stats and verbose_clamp:
            total_lo  = sum(s[1] for s in clamp_stats)
            total_hi  = sum(s[2] for s in clamp_stats)
            total_el  = sum(s[3] for s in clamp_stats)
            print(f"\n[clamp stats]  bound=[{clamp_min}, {clamp_max}]  "
                  f"total_elements={total_el:,}")
            print(f"  lo_clamp: {total_lo:,}  ({100*total_lo/total_el:.3f}%)")
            print(f"  hi_clamp: {total_hi:,}  ({100*total_hi/total_el:.3f}%)")
            print(f"  {'sigma':>8}  {'lo%':>8}  {'hi%':>8}")
            for sv, lo, hi, tot in clamp_stats:
                print(f"  {sv:8.4f}  {100*lo/tot:8.4f}  {100*hi/tot:8.4f}")

        if sp.get('final_denoising', True):
            sigma_last = self.sigmas[-1].item()
            lvl_last   = torch.full((num_samples,), len(self.sigmas) - 1,
                                    dtype=torch.long, device=self.device)
            out_last = self.model(x, lvl_last, class_t)
            psi_last = out_last[0] if (dual and isinstance(out_last, tuple)) else out_last
            if ptarget == 'unconditional':
                x = x + sigma_last * psi_last          
            else:
                x = x + (sigma_last ** 2) * psi_last   

        if self.ema is not None and self.ema.ready:
            self.ema.restore()

        y_gen_np = class_t.cpu().numpy() if (class_t is not None) else None
        return x.cpu(), y_gen_np

    def _nn_labels(self, X_gen: torch.Tensor) -> torch.Tensor:
        """
        Assign pseudo-labels to generated samples via 1-NN lookup against
        the cached (GPU) training set.  Uses the ||a-b||² = ||a||²+||b||²-2<a,b>
        identity so no (N_gen, N_train, D) tensor is ever materialised.

        Args:
            X_gen: (N, D) on GPU

        Returns:
            y_pseudo: (N,) long, on GPU
        """
        gen_sq  = (X_gen ** 2).sum(1, keepdim=True)           

        dists   = gen_sq + self._train_sq.unsqueeze(0) - 2.0 * X_gen @ self._Xt_gpu.T
        nn_idx  = dists.argmin(dim=1)                          
        y_train = torch.from_numpy(self.y_train_np).to(self.device)
        return y_train[nn_idx]

    def _train_tiny_clf(
        self,
        X: torch.Tensor,
        y: torch.Tensor,
        num_classes: int,
        epochs: int = 20,
        hidden: int = 128,
        lr: float = 1e-3,
    ) -> nn.Module:
        """
        Train a tiny 2-layer MLP classifier on GPU for TSTR / binary eval.
        With n=300 and 20 epochs this takes ~0.3 s on GPU.
        """
        D   = X.shape[1]
        clf = nn.Sequential(
            nn.Linear(D, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, num_classes),
        ).to(self.device)
        opt = torch.optim.Adam(clf.parameters(), lr=lr)
        ds  = torch.utils.data.TensorDataset(X, y)
        dl  = torch.utils.data.DataLoader(ds, batch_size=128, shuffle=True)
        with torch.enable_grad():
            clf.train()
            for _ in range(epochs):
                for xb, yb in dl:
                    opt.zero_grad()
                    nn.CrossEntropyLoss()(clf(xb), yb).backward()
                    opt.step()
        return clf

    @torch.no_grad()
    def _clf_accuracy(self, clf: nn.Module, X: torch.Tensor, y: torch.Tensor) -> float:
        clf.eval()
        return (clf(X).argmax(1) == y).float().mean().item()

    @torch.no_grad()
    def quick_eval(self, X_real_np: np.ndarray, num_gen: int = 300) -> Dict[str, float]:
        """
        Lightweight monitoring metrics computed at every checkpoint.
        Target: < 10 s total on GPU (including sample generation).

        Metrics:
          1. mmd_quick     – MMD² (n=300, matmul kernel, no (n,m,D) blow-up)
          2. mean_err      – element-wise mean absolute error
          3. std_err       – element-wise std absolute error
          4. tstr_acc      – TSTR accuracy: train on synthetic, test on real
                             (pseudo-labels via 1-NN from training set)
          5. binary_acc    – Real-vs-generated classifier accuracy
                             (target ≈ 0.50; lower = more indistinguishable)
          4. head_align – mean cosine similarity between primary/auxiliary heads
                          (dual-head only; measures training stability)
          5. per_sigma_loss – model loss at each noise level (tracks denoising quality)

        Returns dict of metric_name → float, ready for TensorBoard/CSV.
        """
        mc   = self.cfg['model']
        dual = mc.get('dual_head', True)

        rng   = np.random.RandomState(self.global_step)
        n_r   = min(num_gen, len(X_real_np))
        idx_r = rng.choice(len(X_real_np), n_r, replace=False)
        X_r   = X_real_np[idx_r]

        t0 = time.time()
        gen_labels = self.y_real_np[idx_r] if self._class_cond else None
        X_gen_t_cpu, y_gen_np = self.sample_vectors(num_samples=n_r, class_labels=gen_labels)
        X_gen    = X_gen_t_cpu.numpy()
        gen_time = time.time() - t0

        results: Dict[str, float] = {'gen_time': gen_time}

        def _mmd_fast(A, B, bw):
            A, B = torch.from_numpy(A), torch.from_numpy(B)
            Asq  = (A ** 2).sum(1, keepdim=True)          
            Bsq  = (B ** 2).sum(1, keepdim=True)           
            dAA  = Asq + Asq.T - 2 * A @ A.T              
            dBB  = Bsq + Bsq.T - 2 * B @ B.T              
            dAB  = Asq + Bsq.T - 2 * A @ B.T              
            Kxx  = torch.exp(-dAA.clamp(0) / (2 * bw**2))
            Kyy  = torch.exp(-dBB.clamp(0) / (2 * bw**2))
            Kxy  = torch.exp(-dAB.clamp(0) / (2 * bw**2))
            n, m = len(A), len(B)
            Kxx.fill_diagonal_(0); Kyy.fill_diagonal_(0)
            return (Kxx.sum()/(n*(n-1)) + Kyy.sum()/(m*(m-1))
                    - 2*Kxy.mean()).item()

        sub  = min(200, len(X_r))
        Xs   = torch.from_numpy(X_r[:sub])
        d    = (Xs.unsqueeze(0) - Xs.unsqueeze(1)).norm(dim=2)
        bw   = d[d > 0].median().item()
        mmd2 = float(np.mean([_mmd_fast(X_r, X_gen, b) for b in [bw/2, bw, bw*2]]))
        results['mmd_quick'] = mmd2

        results['mean_err'] = float(np.abs(X_r.mean(0) - X_gen.mean(0)).mean())
        results['std_err']  = float(np.abs(X_r.std(0)  - X_gen.std(0)).mean())

        if dual:
            self.model.eval()
            batch  = next(self.infinite_loader)
            x_s    = batch[0].to(self.device)[:64]
            c_s    = batch[1].to(self.device)[:64] if self._class_cond else None
            lvl_t  = torch.randint(0, len(self.sigmas), (len(x_s),), device=self.device)
            out    = self.model(x_s, lvl_t, c_s)
            if isinstance(out, tuple):
                psi1, psi2 = out[0].detach(), out[1].detach()

                cos = nn.functional.cosine_similarity(psi1, psi2, dim=1)
                results['head_align_mean']     = cos.mean().item()
                results['head_align_frac_neg'] = (cos < 0).float().mean().item()

        self.model.eval()
        per_sigma = {}
        ptarget = mc.get('prediction_target', 'unconditional')
        nc      = self.cfg['noise']
        alg     = nc['algorithm'].upper()

        for i, sigma_i in enumerate(self.sigmas):
            batch    = next(self.infinite_loader)
            x_clean  = batch[0].to(self.device)[:64]
            c_eval   = batch[1].to(self.device)[:64] if self._class_cond else None
            noise    = torch.randn_like(x_clean)
            x_noisy  = x_clean + sigma_i * noise
            lvl_t    = torch.full((len(x_clean),), i,
                                   dtype=torch.long, device=self.device)

            out = self.model(x_noisy, lvl_t, c_eval)
            psi_hat = out[0] if isinstance(out, tuple) else out

            diff   = x_noisy - x_clean
            sig_sq = (sigma_i ** 2 + 1e-12)
            q0     = nc.get('q0', 1.0)
            denom  = sig_sq * (3 - q0) + (q0 - 1) * diff**2 + 1e-12
            s_teach = -2 * diff / denom

            psi_teach = sigma_i * s_teach
            if ptarget != 'unconditional':

                psi_hat = psi_hat * sigma_i

            err_psi = psi_hat - psi_teach
            loss    = 0.5 * (err_psi ** 2).sum(dim=1).mean().item()
            per_sigma[f'loss_sigma{i}'] = loss

        results.update(per_sigma)

        return results

    def _init_eval_csv(self):
        """Initialise the checkpoint evaluation CSV log."""
        self.eval_csv_path = self.log_dir / 'eval_log.csv'
        headers = ['step', 'mmd_quick', 'mean_err', 'std_err',
                   'head_align_mean', 'head_align_frac_neg', 'gen_time', 'timestamp']
        for i in range(self.cfg['noise']['num_levels']):
            headers.append(f'loss_sigma{i}')
        with open(self.eval_csv_path, 'w') as f:
            f.write(','.join(headers) + '\n')

    def _log_eval_csv(self, metrics: Dict[str, float]):
        row = [
            str(self.global_step),
            f"{metrics.get('mmd_quick',           float('nan')):.6f}",
            f"{metrics.get('mean_err',             float('nan')):.6f}",
            f"{metrics.get('std_err',              float('nan')):.6f}",
            f"{metrics.get('head_align_mean',      float('nan')):.6f}",
            f"{metrics.get('head_align_frac_neg',  float('nan')):.6f}",
            f"{metrics.get('gen_time',             float('nan')):.2f}",
            datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        ]
        for i in range(self.cfg['noise']['num_levels']):
            row.append(f"{metrics.get(f'loss_sigma{i}', float('nan')):.6e}")
        with open(self.eval_csv_path, 'a') as f:
            f.write(','.join(row) + '\n')

    def save_checkpoint(self, tag: str = ''):
        fname = f'ckpt_{tag}.pt' if tag else f'ckpt_step{self.global_step}.pt'
        path  = self.ckpt_dir / fname
        payload = {
            'step':  self.global_step,
            'epoch': self.epoch,
            'model': self.model.state_dict(),
            'optim': self.optim.state_dict(),
            'sched': self.scheduler.state_dict(),
            'cfg':   self.cfg,
        }
        if self.ema is not None:
            payload['ema_shadow'] = self.ema.shadow
            payload['ema_ready']  = self.ema.ready
        torch.save(payload, path)
        print(f"Checkpoint saved: {path}")

    def load_checkpoint(self, path: str):
        payload = torch.load(path, map_location=self.device)
        self.model.load_state_dict(payload['model'])
        self.optim.load_state_dict(payload['optim'])
        if 'sched' in payload:
            self.scheduler.load_state_dict(payload['sched'])
        self.global_step = payload.get('step',  0)
        self.epoch       = payload.get('epoch', 0)
        if self.ema is not None and 'ema_shadow' in payload:
            self.ema.shadow = payload['ema_shadow']
            self.ema.ready  = payload.get('ema_ready', False)
        print(f"Resumed from {path} (step={self.global_step})")

    def train(self):
        tc            = self.cfg['training']
        total_steps   = tc.get('num_steps',       100_000)
        log_interval  = tc.get('log_interval',    100)
        save_interval = tc.get('save_interval',   5000)

        print(f"Starting training for {total_steps} steps...")
        t0       = time.time()
        loss_buf = []

        while self.global_step < total_steps:
            metrics  = self.train_step()
            loss_buf.append(metrics['loss'])
            self.global_step += 1

            if self.global_step % log_interval == 0:
                avg_loss = sum(loss_buf) / len(loss_buf)
                loss_buf = []
                wf = metrics.get('warmup_factor', 0.0)
                mkt_str = ""
                if 'score_err_mkt' in metrics:
                    mkt_str = (f"  err_mkt={metrics['score_err_mkt']:.3f}"
                               f"  err_resid={metrics['score_err_resid']:.3f}")
                print(
                    f"[{self.global_step:>6}/{total_steps}] "
                    f"loss={avg_loss:.4e}  lr={metrics['lr']:.2e}  "
                    f"sigma={metrics['sigma_mean']:.3f}  "
                    f"warmup={wf:.3f}"
                    f"{mkt_str}  "
                    f"elapsed={time.time()-t0:.0f}s"
                )
                if self.writer:
                    self.writer.add_scalar('train/loss',          avg_loss,            self.global_step)
                    self.writer.add_scalar('train/lr',            metrics['lr'],       self.global_step)
                    self.writer.add_scalar('train/warmup_factor', wf,                  self.global_step)
                    if 'loss_log' in metrics:
                        self.writer.add_scalar('train/loss_log',  metrics['loss_log'], self.global_step)
                        self.writer.add_scalar('train/loss_qlog', metrics['loss_qlog'],self.global_step)
                self._log_csv(metrics)

            if self.global_step % save_interval == 0:
                self.save_checkpoint()

                t_eval = time.time()
                eval_m = self.quick_eval(self.X_real_np, num_gen=300)
                dt_eval = time.time() - t_eval

                print(
                    f"  [eval @ {self.global_step}] "
                    f"mmd={eval_m['mmd_quick']:.5f}  "
                    f"mean_err={eval_m['mean_err']:.4f}  "
                    f"std_err={eval_m['std_err']:.4f}  "
                    + (f"align={eval_m.get('head_align_mean', float('nan')):.3f}  "
                       if 'head_align_mean' in eval_m else '')
                    + f"({dt_eval:.1f}s)"
                )

                if self.writer:
                    self.writer.add_scalar('eval/mmd',        eval_m['mmd_quick'], self.global_step)
                    self.writer.add_scalar('eval/mean_err',   eval_m['mean_err'],  self.global_step)
                    self.writer.add_scalar('eval/std_err',    eval_m['std_err'],   self.global_step)
                    if 'head_align_mean' in eval_m:
                        self.writer.add_scalar('eval/head_align',
                                               eval_m['head_align_mean'], self.global_step)
                    for i in range(self.cfg['noise']['num_levels']):
                        k = f'loss_sigma{i}'
                        if k in eval_m:
                            self.writer.add_scalar(f'eval/{k}', eval_m[k], self.global_step)

                self._log_eval_csv(eval_m)

                samples_path = self.sample_dir / f'samples_step{self.global_step}.npy'

                samples, _ = self.sample_vectors(num_samples=512, class_prior=self.class_prior)
                np.save(samples_path, samples.numpy())
                print(f"  Samples saved: {samples_path}")

        self.save_checkpoint(tag='final')
        if self.writer:
            self.writer.close()
        print("Training complete.")
        self._final_eval()

    def _final_eval(self):
        """
        Generate a large sample batch and compute all evaluation metrics.

        Metrics (full versions, more samples than quick_eval):
          1. MMD²          – distributional fidelity (multi-scale RBF)
          2. TSTR          – Train on Synthetic, Test on Real (top-1 acc)
          3. Binary acc    – Real-vs-generated distinguishability (→ 50%)
          4. mean_err      – element-wise mean absolute error
          5. cov_err       – covariance matrix error (Frobenius)
          6. corr_err      – correlation matrix error (Frobenius)

        Results are printed and saved to final_eval.json in the run directory.
        """
        import sys
        sys.path.insert(0, str(Path(__file__).parent))
        from evaluate_vector import (
            mmd, tstr, moment_errors,
            assign_labels_nn, load_uci_real,
        )

        tc = self.cfg['training']
        dc = self.cfg['data']
        n_gen_final = tc.get('n_gen_final', 5000)

        print(f"\n{'='*60}")
        print(f"Final evaluation  (generating {n_gen_final} samples...)")
        print(f"{'='*60}")

        dataset_name = dc['dataset']
        data_dir     = dc['data_dir']
        X_test,  y_test,  _, _ = load_uci_real(dataset_name, data_dir, split='test')
        X_train, y_train, _, _ = load_uci_real(dataset_name, data_dir, split='train')
        num_classes = self.num_classes

        tstr_r = rstr_m = None
        if self._task not in ('generative', 'regression'):
            tstr_r = tstr(X_train, y_train, X_test, y_test, num_classes,
                          device=str(self.device))
        elif self._task == 'regression':
            from evaluate_vector import tstr_regression
            d = dc.get('n_features')
            rstr_m = tstr_regression(X_train[:, :d], X_train[:, d],
                                     X_test[:, :d],  X_test[:, d])

        class_matched = tc.get('class_matched_final_eval', True) and self._class_cond
        if class_matched:
            gen_labels_in = y_test
            n_to_gen      = len(y_test)
        else:
            gen_labels_in = None
            n_to_gen      = n_gen_final
        mode_str = ('class-matched' if class_matched
                    else ('prior-sampled' if self._class_cond else 'unconditional'))

        n_eval_seeds = int(tc.get('n_eval_seeds', 1))
        all_runs: list[dict] = []

        for seed_i in range(n_eval_seeds):
            print(f"\n  [seed {seed_i+1}/{n_eval_seeds}] Generating {n_to_gen} {mode_str} samples...")
            torch.manual_seed(seed_i)
            np.random.seed(seed_i)

            t0 = time.time()
            X_gen_t, y_gen_all = self.sample_vectors(
                num_samples=n_to_gen, class_labels=gen_labels_in
            )
            X_gen = X_gen_t.numpy().astype(np.float32)
            print(f"    Done in {time.time()-t0:.1f}s  range=[{X_gen.min():.2f}, {X_gen.max():.2f}]")

            if seed_i == 0:
                final_npy = self.sample_dir / 'samples_final.npy'
                np.save(final_npy, X_gen)
                if y_gen_all is not None:
                    np.save(self.sample_dir / 'labels_final.npy', y_gen_all)
                print(f"    Saved: {final_npy}")

            if class_matched:
                X_r, X_g = X_test, X_gen
                y_r = y_test
                y_g = y_gen_all.astype(np.int64)
            else:
                n_real = min(len(X_test), n_gen_final)
                n_sub  = min(len(X_gen),  n_gen_final)
                rng    = np.random.RandomState(seed_i)
                idx_r  = rng.choice(len(X_test), n_real, replace=False)
                idx_g  = rng.choice(len(X_gen),  n_sub,  replace=False)
                X_r, X_g = X_test[idx_r], X_gen[idx_g]
                y_r = y_test[idx_r]
                if self._task == 'regression':
                    y_g = None
                elif y_gen_all is not None:
                    y_g = y_gen_all[idx_g].astype(np.int64)
                else:
                    y_g = assign_labels_nn(X_g, X_train, y_train)

            run = {}
            run['mmd'] = mmd(X_r, X_g)
            run.update(moment_errors(X_r, X_g))

            if self._task == 'regression':
                d = dc.get('n_features')
                tstr_m = tstr_regression(X_g[:, :d], X_g[:, d],
                                         X_test[:, :d], X_test[:, d])
                run.update({f'tstr_{k}': v for k, v in tstr_m.items()})
            elif self._task != 'generative':
                tstr_m = tstr(X_g, y_g, X_test, y_test, num_classes,
                              device=str(self.device))
                run['tstr_acc'] = tstr_m['acc']
                run['tstr_f1']  = tstr_m['f1']

            all_runs.append(run)
            print(f"    MMD={run['mmd']:.6f}" +
                  (f"  TSTR_acc={run['tstr_acc']*100:.2f}%" if 'tstr_acc' in run else '') +
                  (f"  TSTR_R2={run.get('tstr_r2', float('nan')):.4f}" if 'tstr_r2' in run else ''))

        metric_keys = list(all_runs[0].keys())
        agg = {}
        for k in metric_keys:
            vals = [r[k] for r in all_runs]
            agg[f'{k}_mean'] = float(np.mean(vals))
            agg[f'{k}_std']  = float(np.std(vals, ddof=0))

        if tstr_r is not None:
            agg['trtr_acc'] = tstr_r['acc']
            agg['trtr_f1']  = tstr_r['f1']
        if rstr_m is not None:
            agg.update({f'rstr_{k}': v for k, v in rstr_m.items()})

        results = {'step': self.global_step,
                   'n_eval_seeds': n_eval_seeds,
                   'n_gen_per_seed': n_to_gen,
                   **agg}

        SEP = '-' * 68
        print(f"\n{SEP}")
        print(f"  Final eval  step={self.global_step}  seeds={n_eval_seeds}  mode={mode_str}")
        print(SEP)
        print(f"  {'Metric':<32}  {'Mean':>10}  {'Std':>10}")
        print(SEP)

        def _row(label, key, scale=1.0, fmt='.6f', unit=''):
            m = agg.get(f'{key}_mean', float('nan')) * scale
            s = agg.get(f'{key}_std',  float('nan')) * scale
            print(f"  {label:<32}  {m:>10{fmt}}  {s:>10{fmt}}{unit}")

        _row('MMD2',                    'mmd',      fmt='.6f')
        if self._task == 'regression':
            _row('TSTR R2',             'tstr_r2',  fmt='.4f')
            _row('TSTR RMSE',           'tstr_rmse',fmt='.4f')
            _row('TSTR MAE',            'tstr_mae', fmt='.4f')
            if rstr_m:
                print(f"  {'RSTR R2  (real baseline)':<32}  {rstr_m.get('r2', float('nan')):>10.4f}  {'—':>10}")
        elif self._task != 'generative':
            _row('TSTR accuracy (%)',   'tstr_acc', scale=100, fmt='.2f', unit='%')
            _row('TSTR macro-F1 (%)',   'tstr_f1',  scale=100, fmt='.2f', unit='%')
            if tstr_r:
                print(f"  {'TRTR accuracy (baseline)':<32}  {tstr_r['acc']*100:>10.2f}%  {'—':>10}")
                print(f"  {'TRTR macro-F1 (baseline)':<32}  {tstr_r['f1']*100:>10.2f}%  {'—':>10}")
        _row('Mean error',              'mean_err', fmt='.6f')
        _row('Covariance error (Frob)', 'cov_err',  fmt='.4f')
        _row('Correlation error (Frob)','corr_err', fmt='.4f')
        print(SEP)
        print(f"  n_real={len(X_r)}, n_gen_per_seed={n_to_gen}\n")

        out_json = self.run_dir / 'final_eval.json'
        with open(out_json, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"  Results saved: {out_json}")

        if dataset_name == 'ff100':
            try:
                _eval_root = Path(__file__).parent.parent
                sys.path.insert(0, str(_eval_root))
                from evaluate_ff100 import run as _ff100_run
                sp = self.cfg.get('sampling', {})
                print(f"\n{'='*60}")
                print(f"FF100 stylized-facts evaluation")
                print(f"{'='*60}")
                _ff100_run(
                    ckpt_path=str(self.ckpt_dir / 'ckpt_final.pt'),
                    n_gen=max(n_gen_final, 2000),
                    data_dir=data_dir,
                    step_size_mkt=sp.get('step_size_mkt', None),
                    step_size_res=sp.get('step_size_res', None),
                    sigma_max_mkt=sp.get('sigma_max_mkt', None),
                    sigma_max_res=sp.get('sigma_max_res', None),
                    sigma_max_res_per_class=sp.get('sigma_max_res_per_class', None),
                )
            except Exception as _e:
                print(f"  [FF100 eval skipped: {_e}]")

        if dataset_name == 'ff48':
            try:
                _eval_root = Path(__file__).parent.parent
                sys.path.insert(0, str(_eval_root))
                from evaluate_ff48 import run as _ff48_run
                sp = self.cfg.get('sampling', {})
                print(f"\n{'='*60}")
                print(f"FF48 stylized-facts evaluation")
                print(f"{'='*60}")
                _ff48_run(
                    ckpt_path=str(self.ckpt_dir / 'ckpt_final.pt'),
                    n_gen=max(n_gen_final, 2000),
                    data_dir=data_dir,
                    step_size_mkt=sp.get('step_size_mkt', None),
                    step_size_res=sp.get('step_size_res', None),
                    sigma_max_mkt=sp.get('sigma_max_mkt', None),
                    sigma_max_res=sp.get('sigma_max_res', None),
                    sigma_max_res_per_class=sp.get('sigma_max_res_per_class', None),
                )
            except Exception as _e:
                print(f"  [FF48 eval skipped: {_e}]")

        if self.writer:
            for k, v in results.items():
                if isinstance(v, float):
                    self.writer.add_scalar(f'final/{k}', v, self.global_step)

def _load_yaml(path: str) -> dict:
    import yaml
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def main():
    parser = argparse.ArgumentParser(description='Train TSMLD on vector datasets')
    parser.add_argument('--config', required=True, help='Path to YAML config')
    parser.add_argument('--resume', default=None,   help='Checkpoint path to resume')
    parser.add_argument('--corrupt_suffix', default=None,
                        help='Load corrupted training data (e.g. feat05, samp10). '
                             'Run prepare_corrupted_data.py first.')
    args = parser.parse_args()

    cfg = _load_yaml(args.config)
    if args.corrupt_suffix:
        cfg.setdefault('data', {})['corrupt_suffix'] = args.corrupt_suffix

    trainer = VectorTrainer(cfg)

    if args.resume:
        trainer.load_checkpoint(args.resume)

    trainer.train()

if __name__ == '__main__':
    main()
