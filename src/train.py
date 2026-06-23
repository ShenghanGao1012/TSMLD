"""
Main training script for T(N)SBG
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import numpy as np
import os
import json
from pathlib import Path
from tqdm import tqdm
from typing import Optional, Dict, Any, List
import time
from datetime import datetime

from config import ExperimentConfig, get_config, save_config, print_config
from data_loader import get_data_loaders, InfiniteDataLoader, save_image_grid
from models import UNet
from noise_generators import TsallisGaussianNoiseGenerator, TsallisGaussianBatchSampler
from tsallis_distributions import (
    TSMLDLoss, TNSBGLoss, DualHeadTSMLDLoss, DualHeadTNSBGLoss, SMLDLoss,
    ScalarHeadTSMLDLoss, ScalarHeadTNSBGLoss
)
from samplers import TSMLDSampler, TNSBGSampler, AnnealedSampler

class EMAModel:
    """
    Exponential Moving Average of model parameters
    """
    
    def __init__(self, model: nn.Module, decay: float = 0.9999):
        """
        Initialize EMA model
        
        Args:
            model: PyTorch model
            decay: EMA decay rate
        """
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        self.ready = False  

        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()
    
    def update(self):
        """Update EMA parameters"""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                new_average = (1.0 - self.decay) * param.data + self.decay * self.shadow[name]
                self.shadow[name] = new_average.clone()
    
    def apply_shadow(self):
        """Apply EMA parameters to model"""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data.clone()  
                param.data = self.shadow[name].clone()  

    def restore(self):
        """Restore original parameters"""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                param.data = self.backup[name].clone()  
        self.backup = {}

class Trainer:
    """
    Main trainer class for T(N)SBG
    """
    
    def __init__(self, config: ExperimentConfig, resume_dir: str = None):
        """
        Initialize trainer

        Args:
            config: Experiment configuration
            resume_dir: Optional path to existing run directory (for resuming training)
        """
        self.config = config
        self.device = torch.device(config.device)
        self.resume_dir = resume_dir

        self.set_seed(config.seed)

        self.run_timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self._prepare_run_directories()
        print(f"Artifacts will be saved under: {self.config.run_dir}")

        os.makedirs(config.output_dir, exist_ok=True)
        os.makedirs(config.checkpoint_dir, exist_ok=True)
        os.makedirs(config.sample_dir, exist_ok=True)
        os.makedirs(config.log_dir, exist_ok=True)
        

        print("Loading datasets...")
        self.train_loader, self.test_loader = get_data_loaders(config, num_workers=4, persistent_workers=True)
        self.infinite_loader = InfiniteDataLoader(self.train_loader)

        self.sigmas = self.create_sigma_schedule()

        print("Initializing model...")
        self.model = self.build_model()
        self.model = self.model.to(self.device)
        

        if config.model.use_ema:
            self.ema_model = EMAModel(self.model, config.model.ema_decay)
        else:
            self.ema_model = None
        

        self.loss_fn = self.build_loss_fn()
        

        self.optimizer = self.build_optimizer()
        

        self.scheduler = self.build_scheduler()
        

        self.sampler = self.build_sampler()
        

        self.noise_gen = TsallisGaussianNoiseGenerator()
        self.noise_sampler = TsallisGaussianBatchSampler(self.noise_gen)

        self.scaler = torch.amp.GradScaler('cuda')

        print("✓ Using on-the-fly Tsallis Gaussian noise generation (Element-wise GSM)")

        self.writer = SummaryWriter(config.log_dir)

        self.train_log_path = os.path.join(config.log_dir, 'training_log.csv')
        self.epoch_log_path = os.path.join(config.log_dir, 'epoch_log.csv')
        self._init_training_log()
        self._init_epoch_log()

        self.global_step = 0
        self.epoch = 0
        self.best_fid = float('inf')

    def _prepare_run_directories(self):
        """Create run-specific directory structure based on config."""

        if self.resume_dir is not None:
            run_path = Path(self.resume_dir).expanduser()
            if not run_path.exists():
                raise ValueError(f"Resume directory does not exist: {self.resume_dir}")
            print(f"Resuming in existing run directory: {run_path}")
            self.config.run_name = run_path.name
        else:

            runs_root = Path(self.config.runs_root).expanduser()
            runs_root.mkdir(parents=True, exist_ok=True)

            if not self.config.run_name:
                self.config.run_name = self._build_run_name()

            base_name = self.config.run_name
            run_path = runs_root / base_name
            counter = 1
            while run_path.exists():
                candidate = f"{base_name}_{counter:02d}"
                run_path = runs_root / candidate
                counter += 1
            self.config.run_name = run_path.name
            run_path.mkdir(parents=True, exist_ok=True)

        self.config.run_dir = str(run_path)
        self.config.output_dir = str(run_path / 'outputs')
        self.config.checkpoint_dir = str(run_path / 'checkpoints')
        self.config.sample_dir = str(run_path / 'samples')
        self.config.log_dir = str(run_path / 'logs')

        for subdir in [self.config.output_dir, self.config.checkpoint_dir,
                       self.config.sample_dir, self.config.log_dir]:
            Path(subdir).mkdir(parents=True, exist_ok=True)

        self.run_dir = run_path

        metadata_path = run_path / 'run_metadata.json'
        metadata = {
            'run_timestamp': self.run_timestamp,
            'run_name': self.config.run_name,
            'seed': self.config.seed,
            'algorithm': self.config.noise.algorithm,
            'sampling_step_size': self.config.sampling.step_size,
            'sampling_step_scaling': self.config.sampling.step_scaling,
            'noise_steps_per_level': self.config.noise.steps_per_level,
            'loss_weight_type': self.config.training.loss_weight_type,
        }
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2)

    def _build_run_name(self) -> str:
        """Construct informative run folder name."""
        parts: List[str] = [self.run_timestamp]

        if self.config.name:
            parts.append(self.config.name)
        if self.config.data.dataset:
            parts.append(self.config.data.dataset.lower())

        algo = self.config.noise.algorithm.upper()
        parts.append(algo.lower())

        if algo == 'TSMLD':
            parts.append(f"q{self.config.noise.q0:.3f}")
        else:
            parts.append(f"lambda{self.config.noise.lambda_param:.3f}")
            parts.append(f"kappa{self.config.noise.kappa:.3f}")

        parts.extend([
            f"eta{self.config.sampling.step_size:.2e}",
            f"steps{self.config.noise.steps_per_level}",
            f"scale{self.config.sampling.step_scaling}",
            f"seed{self.config.seed}",
            f"lw{self.config.training.loss_weight_type}",
        ])

        safe_parts = [p.replace('/', '-').replace(' ', '') for p in parts if p]
        return '_'.join(safe_parts)
    
    def set_seed(self, seed: int):
        """Set random seeds for reproducibility"""
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)

    def _init_training_log(self):
        """Initialize CSV training log file with headers"""
        dual_head = getattr(self.config.model, 'dual_head', False)

        headers = ['step', 'epoch', 'loss', 'lr', 'sigma_mean', 'q_mean']

        if dual_head:
            headers.extend([
                'loss_log',           
                'loss_qlog',          
                'loss_qlog_scaled',   
                'warmup_factor'       
            ])

        headers.append('timestamp')

        with open(self.train_log_path, 'w', encoding='utf-8') as f:
            f.write(','.join(headers) + '\n')

        print(f"✓ Training log initialized: {self.train_log_path}")

    def _log_to_csv(self, metrics: Dict[str, Any]):
        """Append metrics to CSV training log"""
        dual_head = getattr(self.config.model, 'dual_head', False)

        row = [
            str(self.global_step),
            str(self.epoch),
            f"{metrics['loss']:.8e}",
            f"{metrics['lr']:.8e}",
            f"{metrics['sigma_mean']:.6f}",
            f"{metrics['q_mean']:.6f}" if 'q_mean' in metrics else "N/A"
        ]

        if dual_head and 'loss_log' in metrics:
            row.extend([
                f"{metrics['loss_log']:.8e}",
                f"{metrics['loss_qlog']:.8e}",
                f"{metrics['loss_qlog_scaled']:.8e}",
                f"{metrics['warmup_factor']:.6f}"
            ])
        elif dual_head:
            row.extend(['', '', '', ''])

        row.append(datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

        with open(self.train_log_path, 'a', encoding='utf-8') as f:
            f.write(','.join(row) + '\n')

    def _init_epoch_log(self):
        """Initialize CSV epoch log file with headers"""
        dual_head = getattr(self.config.model, 'dual_head', False)

        headers = ['epoch', 'steps', 'avg_loss', 'avg_loss_min_sigma', 'epoch_time']

        if dual_head:
            headers.extend([
                'avg_loss_log',       
                'avg_loss_qlog',      
                'avg_warmup_factor',  
                'align_mean',         
                'align_frac_neg',     
                'align_sigma_max',    
                'align_sigma_mid',    
                'align_sigma_min'     
            ])

        headers.append('timestamp')

        with open(self.epoch_log_path, 'w', encoding='utf-8') as f:
            f.write(','.join(headers) + '\n')

        print(f"✓ Epoch log initialized: {self.epoch_log_path}")

    def _log_epoch_to_csv(self, epoch: int, steps: int, avg_loss: float,
                          avg_loss_min_sigma: float, epoch_time: float,
                          avg_loss_log: float = 0.0, avg_loss_qlog: float = 0.0,
                          avg_warmup_factor: float = 0.0,
                          align_metrics: Optional[Dict[str, float]] = None):
        """Append epoch metrics to CSV epoch log"""
        dual_head = getattr(self.config.model, 'dual_head', False)

        row = [
            str(epoch),
            str(steps),
            f"{avg_loss:.8e}",
            f"{avg_loss_min_sigma:.8e}",
            f"{epoch_time:.2f}"
        ]

        if dual_head:
            row.extend([
                f"{avg_loss_log:.8e}",
                f"{avg_loss_qlog:.8e}",
                f"{avg_warmup_factor:.6f}"
            ])

            if align_metrics:
                row.extend([
                    f"{align_metrics.get('align_mean', float('nan')):.6f}",
                    f"{align_metrics.get('align_frac_neg', float('nan')):.6f}",
                    f"{align_metrics.get('align_sigma_max', float('nan')):.6f}",
                    f"{align_metrics.get('align_sigma_mid', float('nan')):.6f}",
                    f"{align_metrics.get('align_sigma_min', float('nan')):.6f}"
                ])
            else:
                row.extend(['nan'] * 5)

        row.append(datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

        with open(self.epoch_log_path, 'a', encoding='utf-8') as f:
            f.write(','.join(row) + '\n')

    def build_model(self) -> nn.Module:
        """Build the score model"""
        from models import get_channel_multipliers, RefineNetNCSN, CondRefineNetDilated, RefineNetDilated

        architecture = self.config.model.architecture
        prediction_target = getattr(self.config.model, 'prediction_target', 'score')

        if architecture == 'refinenet':
            if prediction_target == 'unconditional':

                print("Building RefineNetDilated (Unconditional - no noise level input)...")
                model = RefineNetDilated(self.config)
            else:

                print("Building CondRefineNetDilated (NCSNv2 architecture)...")
                model = CondRefineNetDilated(self.config)
        elif architecture == 'refinenet_ncsn':

            model = RefineNetNCSN(
                in_channels=self.config.data.channels,
                out_channels=self.config.data.channels,
                channels=self.config.model.channels,
                num_res_blocks=self.config.model.num_res_blocks,
                dropout=self.config.model.dropout,
                attention_resolutions=self.config.model.attention_resolutions,
                image_size=self.config.data.image_size,
                num_classes=self.config.noise.num_levels,
                use_single_downsample=self.config.model.use_single_downsample,
                normalization=getattr(self.config.model, 'normalization', 'batch_norm')
            )
        else:

            channel_multipliers = get_channel_multipliers(self.config.model.depth)

            dilation_rates = None  
            if not self.config.model.use_dilation:

                dilation_rates = [1] * len(channel_multipliers)

            model = UNet(
                in_channels=self.config.data.channels,
                out_channels=self.config.data.channels,
                channels=self.config.model.channels,
                channel_multipliers=channel_multipliers,
                num_res_blocks=2,
                dropout=self.config.model.dropout,
                attention_resolutions=self.config.model.attention_resolutions,
                dilation_rates=dilation_rates,
                image_size=self.config.data.image_size,
                conditional=True,
                use_ema=self.config.model.use_ema
            )

        dual_head = getattr(self.config.model, 'dual_head', False)
        if dual_head:
            model.dual_head = True
            dual_head_mode = getattr(self.config.model, 'dual_head_mode', 'vector')
            if dual_head_mode == 'scalar':
                print("  Dual-head mode enabled (scalar - hard collinearity: s^(q) = α·s^log)")
            else:
                print("  Dual-head mode enabled (vector - independent heads)")

        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Model parameters: {total_params:,} (Trainable: {trainable_params:,})")

        return model
    
    def build_loss_fn(self):
        """Build loss function based on algorithm"""

        loss_weight_fn = None
        if self.config.training.use_loss_weight:
            weight_type = self.config.training.loss_weight_type

            if weight_type == 'sigma_squared':

                loss_weight_fn = lambda sigma: sigma ** 2

            elif weight_type == 'sigma_linear':

                loss_weight_fn = lambda sigma: sigma

            elif weight_type == 'sigma_inverse_squared':

                loss_weight_fn = lambda sigma: 1.0 / (sigma ** 2 + 1e-12)

            elif weight_type == 'sigma_inverse_linear':

                loss_weight_fn = lambda sigma: 1.0 / (sigma + 1e-12)

            elif weight_type == 'tsmld_hybrid':

                def tsmld_hybrid_weight(sigma):
                    """
                    Hybrid weight for TSMLD:
                    - λ(σ) = 0.1 for σ < 0.05 (small sigma layers, levels 1-3)
                    - λ(σ) = σ²  otherwise (larger sigma layers, levels 4+)
                    """
                    weights = sigma ** 2
                    small_sigma_mask = sigma < 0.05
                    weights = torch.where(
                        small_sigma_mask,
                        torch.tensor(0.1, device=sigma.device, dtype=sigma.dtype),
                        weights
                    )
                    return weights
                loss_weight_fn = tsmld_hybrid_weight

            elif weight_type == 'constant' or weight_type == 'none':

                loss_weight_fn = lambda sigma: torch.ones_like(sigma)

            else:
                raise ValueError(f"Unknown loss weight type: {weight_type}")
        

        prediction_target = getattr(self.config.model, 'prediction_target', 'score')

        dual_head = getattr(self.config.model, 'dual_head', False)
        lambda_q = getattr(self.config.training, 'lambda_q', 0.01)
        warmup_steps = getattr(self.config.training, 'tsallis_weight_warmup_steps', 1000)

        clip_enabled = getattr(self.config.training, 'log_weight_clip_enabled', True)
        if clip_enabled:
            log_weight_clip = (
                getattr(self.config.training, 'log_weight_clip_min', -10.0),
                getattr(self.config.training, 'log_weight_clip_max', 10.0)
            )
        else:
            log_weight_clip = None

        if dual_head:

            weight_uniform_mix = getattr(self.config.training, 'weight_uniform_mix', 0.0)
            delay_steps = getattr(self.config.training, 'tsallis_weight_delay_steps', 0)

            dual_head_mode = getattr(self.config.model, 'dual_head_mode', 'vector')

            if dual_head_mode == 'scalar':

                if self.config.noise.algorithm == 'TSMLD':
                    return ScalarHeadTSMLDLoss(
                        q0=self.config.noise.q0,
                        lambda_q=lambda_q,
                        delay_steps=delay_steps,
                        warmup_steps=warmup_steps,
                        epsilon=self.config.noise.epsilon,
                        loss_weight_fn=loss_weight_fn,
                        log_weight_clip=log_weight_clip,
                        prediction_target=prediction_target,
                        weight_uniform_mix=weight_uniform_mix
                    )
                else:  
                    return ScalarHeadTNSBGLoss(
                        sigma_min=self.config.noise.sigma_min,
                        sigma_max=self.config.noise.sigma_max,
                        lambda_param=self.config.noise.lambda_param,
                        kappa=self.config.noise.kappa,
                        lambda_q=lambda_q,
                        delay_steps=delay_steps,
                        warmup_steps=warmup_steps,
                        epsilon=self.config.noise.epsilon,
                        loss_weight_fn=loss_weight_fn,
                        log_weight_clip=log_weight_clip,
                        prediction_target=prediction_target,
                        weight_uniform_mix=weight_uniform_mix
                    )
            else:

                if self.config.noise.algorithm == 'TSMLD':
                    return DualHeadTSMLDLoss(
                        q0=self.config.noise.q0,
                        lambda_q=lambda_q,
                        delay_steps=delay_steps,
                        warmup_steps=warmup_steps,
                        epsilon=self.config.noise.epsilon,
                        loss_weight_fn=loss_weight_fn,
                        log_weight_clip=log_weight_clip,
                        prediction_target=prediction_target,
                        weight_uniform_mix=weight_uniform_mix
                    )
                else:  
                    return DualHeadTNSBGLoss(
                        sigma_min=self.config.noise.sigma_min,
                        sigma_max=self.config.noise.sigma_max,
                        lambda_param=self.config.noise.lambda_param,
                        kappa=self.config.noise.kappa,
                        lambda_q=lambda_q,
                        delay_steps=delay_steps,
                        warmup_steps=warmup_steps,
                        epsilon=self.config.noise.epsilon,
                        loss_weight_fn=loss_weight_fn,
                        log_weight_clip=log_weight_clip,
                        prediction_target=prediction_target,
                        weight_uniform_mix=weight_uniform_mix
                    )
        else:

            if self.config.noise.algorithm == 'SMLD':

                return SMLDLoss(
                    epsilon=self.config.noise.epsilon,
                    loss_weight_fn=loss_weight_fn,
                    prediction_target=prediction_target,
                    anneal_power=getattr(self.config.training, 'anneal_power', 2.0)
                )
            elif self.config.noise.algorithm == 'TSMLD':
                return TSMLDLoss(
                    q0=self.config.noise.q0,
                    epsilon=self.config.noise.epsilon,
                    score_clip=self.config.noise.score_clip,
                    loss_weight_fn=loss_weight_fn,
                    prediction_target=prediction_target
                )
            else:  
                return TNSBGLoss(
                    sigma_min=self.config.noise.sigma_min,
                    sigma_max=self.config.noise.sigma_max,
                    lambda_param=self.config.noise.lambda_param,
                    kappa=self.config.noise.kappa,
                    epsilon=self.config.noise.epsilon,
                    score_clip=self.config.noise.score_clip,
                    loss_weight_fn=loss_weight_fn,
                    prediction_target=prediction_target
                )
    
    def build_optimizer(self) -> optim.Optimizer:
        """Build optimizer"""
        if self.config.training.optimizer == 'adam':
            return optim.Adam(
                self.model.parameters(),
                lr=self.config.training.learning_rate,
                betas=(self.config.training.adam_beta1, self.config.training.adam_beta2),
                eps=self.config.training.adam_eps,
                weight_decay=self.config.training.weight_decay
            )
        elif self.config.training.optimizer == 'adamw':
            return optim.AdamW(
                self.model.parameters(),
                lr=self.config.training.learning_rate,
                weight_decay=self.config.training.weight_decay
            )
        else:
            raise ValueError(f"Unknown optimizer: {self.config.training.optimizer}")
    
    def build_scheduler(self):
        """Build learning rate scheduler with optional warmup"""
        total_steps = self.config.training.num_epochs * len(self.train_loader)
        lr_warmup_steps = getattr(self.config.training, 'lr_warmup_steps', 0)

        if self.config.training.lr_schedule == 'constant':
            main_scheduler = None
        elif self.config.training.lr_schedule == 'cosine':
            main_scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=total_steps - lr_warmup_steps  
            )
        elif self.config.training.lr_schedule == 'linear':
            main_scheduler = optim.lr_scheduler.LinearLR(
                self.optimizer,
                start_factor=1.0,
                end_factor=0.1,
                total_iters=total_steps - lr_warmup_steps
            )
        else:
            main_scheduler = None

        if lr_warmup_steps > 0:
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                warmup_scheduler = optim.lr_scheduler.LinearLR(
                    self.optimizer,
                    start_factor=1e-8,
                    end_factor=1.0,
                    total_iters=lr_warmup_steps
                )
                if main_scheduler is not None:
                    return optim.lr_scheduler.SequentialLR(
                        self.optimizer,
                        schedulers=[warmup_scheduler, main_scheduler],
                        milestones=[lr_warmup_steps]
                    )
                else:
                    return warmup_scheduler

        return main_scheduler
    
    def build_sampler(self):
        """Build sampler for generation - creates a fresh sampler with current model state"""

        prediction_target = getattr(self.config.model, 'prediction_target', 'score')

        def score_fn(x, sigma, q):
            """
            Score function for sampling
            Args:
                x: input tensor
                sigma: noise level (float)
                q: q parameter (unused for model, only for TSMLD/TNSBG)
            """
            self.model.eval()
            with torch.no_grad():

                ema_warmup_steps = getattr(self.config.training, 'ema_warmup_steps', 0)
                use_ema = (self.ema_model is not None and
                          self.global_step >= ema_warmup_steps and
                          self.ema_model.ready)

                if prediction_target == 'unconditional':

                    if use_ema:
                        self.ema_model.apply_shadow()
                        model_output = self.model(x)
                        self.ema_model.restore()
                    else:
                        model_output = self.model(x)
                else:

                    if isinstance(sigma, float):
                        sigma_tensor = torch.tensor(sigma, device=self.device)
                    else:
                        sigma_tensor = sigma

                    distances = torch.abs(self.sigmas - sigma_tensor)
                    level_idx = torch.argmin(distances).item()

                    batch_size = x.shape[0]
                    level_idx_batch = torch.full((batch_size,), level_idx,
                                                dtype=torch.long, device=self.device)

                    if use_ema:
                        self.ema_model.apply_shadow()
                        model_output = self.model(x, level_idx_batch)
                        self.ema_model.restore()
                    else:
                        model_output = self.model(x, level_idx_batch)

                dual_head = getattr(self.config.model, 'dual_head', False)
                if dual_head and isinstance(model_output, tuple):
                    score = model_output[0]  
                else:
                    score = model_output
            return score

        prediction_target = getattr(self.config.model, 'prediction_target', 'score')
        tsallis_dist = self.loss_fn.tsallis_dist if hasattr(self.loss_fn, 'tsallis_dist') else None

        update_clip_enabled = getattr(self.config.sampling, 'update_clip_enabled', False)
        update_clip_rms = getattr(self.config.sampling, 'update_clip_rms', 0.1)
        dynamic_thresh_enabled = getattr(self.config.sampling, 'dynamic_thresh_enabled', False)
        dynamic_thresh_quantile = getattr(self.config.sampling, 'dynamic_thresh_quantile', 0.995)
        dynamic_thresh_at_level_end = getattr(self.config.sampling, 'dynamic_thresh_at_level_end', True)

        langevin_clamp_enabled = getattr(self.config.sampling, 'langevin_clamp_enabled', False)
        langevin_clamp_min = getattr(self.config.sampling, 'langevin_clamp_min', 0.0)
        langevin_clamp_max = getattr(self.config.sampling, 'langevin_clamp_max', 1.0)
        langevin_clamp_mode = getattr(self.config.sampling, 'langevin_clamp_mode', 'every_step')

        if self.config.noise.algorithm == 'TSMLD':
            base_sampler = TSMLDSampler(
                score_fn=score_fn,
                q0=self.config.noise.q0,
                base_step_size=self.config.sampling.step_size,
                D0=self.config.sampling.D0,
                device=self.device,
                step_scaling=self.config.sampling.step_scaling,
                prediction_target=prediction_target,
                tsallis_dist=tsallis_dist,
                update_clip_enabled=update_clip_enabled,
                update_clip_rms=update_clip_rms,
                dynamic_thresh_enabled=dynamic_thresh_enabled,
                dynamic_thresh_quantile=dynamic_thresh_quantile,
                dynamic_thresh_at_level_end=dynamic_thresh_at_level_end,
                langevin_clamp_enabled=langevin_clamp_enabled,
                langevin_clamp_min=langevin_clamp_min,
                langevin_clamp_max=langevin_clamp_max,
                langevin_clamp_mode=langevin_clamp_mode,
            )
        else:  
            base_sampler = TNSBGSampler(
                score_fn=score_fn,
                sigma_min=self.config.noise.sigma_min,
                sigma_max=self.config.noise.sigma_max,
                lambda_param=self.config.noise.lambda_param,
                kappa=self.config.noise.kappa,
                base_step_size=self.config.sampling.step_size,
                D0=self.config.sampling.D0,
                device=self.device,
                step_scaling=self.config.sampling.step_scaling,
                prediction_target=prediction_target,
                tsallis_dist_instance=tsallis_dist,
                update_clip_enabled=update_clip_enabled,
                update_clip_rms=update_clip_rms,
                dynamic_thresh_enabled=dynamic_thresh_enabled,
                dynamic_thresh_quantile=dynamic_thresh_quantile,
                dynamic_thresh_at_level_end=dynamic_thresh_at_level_end,
                langevin_clamp_enabled=langevin_clamp_enabled,
                langevin_clamp_min=langevin_clamp_min,
                langevin_clamp_max=langevin_clamp_max,
                langevin_clamp_mode=langevin_clamp_mode,
            )

        return AnnealedSampler(
            base_sampler,
            num_levels=self.config.noise.num_levels,
            sigma_min=self.config.noise.sigma_min,
            sigma_max=self.config.noise.sigma_max
        )
    
    def create_sigma_schedule(self) -> torch.Tensor:
        """
        Create sigma schedule using specified method

        Returns:
            Tensor of sigma values (sorted from high to low)
        """
        if self.config.noise.schedule_method == 'quantile_matching':

            from quantile_matching_noise_schedule import QuantileMatchingSchedule

            img_dim = self.config.data.channels * self.config.data.image_size ** 2

            schedule = QuantileMatchingSchedule(
                beta=self.config.noise.quantile_beta,
                dimension=img_dim,
                overlap=self.config.noise.quantile_overlap,
                sigma_min=self.config.noise.sigma_min,
                sigma_max=self.config.noise.sigma_max
            )

            sigmas_np = schedule.generate_schedule(verbose=False)

            sigmas_np = sigmas_np[::-1].copy()  
            sigmas = torch.tensor(sigmas_np, device=self.device, dtype=torch.float32)

            actual_num_levels = len(sigmas)
            if actual_num_levels != self.config.noise.num_levels:
                print(f"⚠️  Updating num_levels: {self.config.noise.num_levels} → {actual_num_levels}")
                self.config.noise.num_levels = actual_num_levels

            print(f"✅ Generated {len(sigmas)} sigma levels using quantile matching")
            print(f"   Sigma range: [{sigmas.min().item():.6f}, {sigmas.max().item():.6f}]")

        else:

            log_sigma_min = np.log(self.config.noise.sigma_min)
            log_sigma_max = np.log(self.config.noise.sigma_max)
            log_sigmas = np.linspace(log_sigma_max, log_sigma_min, self.config.noise.num_levels)
            sigmas = torch.tensor(np.exp(log_sigmas), device=self.device, dtype=torch.float32)

            print(f"✅ Generated {len(sigmas)} sigma levels using log-linear schedule")

        return sigmas
    
    def train_step(self) -> Dict[str, float]:
        """Single training step"""
        self.model.train()

        batch = next(self.infinite_loader)
        if len(batch) == 3:
            x_clean, _, image_indices = batch  
        else:
            x_clean, _ = batch  
            image_indices = None  

        x_clean = x_clean.to(self.device)
        batch_size = x_clean.shape[0]

        use_dequantization = getattr(self.config.data, 'use_dequantization', True)
        if use_dequantization:
            from data_loader import dequantize
            x_clean = dequantize(x_clean)

        sigma_min_level = self.sigmas[-1]  

        level_idx = torch.randint(0, len(self.sigmas), (batch_size,), device=self.device)
        sigma = self.sigmas[level_idx]

        if self.config.noise.algorithm == 'SMLD':

            noise = torch.randn_like(x_clean)
            q_values = None  
        elif self.config.noise.algorithm == 'TSMLD':

            q_values = self.config.noise.q0
            noise = self.noise_sampler.sample_batch(
                batch_size=batch_size,
                shape=x_clean.shape[1:],
                q=q_values,
                device=self.device,
                dtype=x_clean.dtype
            )
        else:  

            q_values = self.loss_fn.tsallis_dist.q_schedule(
                sigma, self.config.noise.sigma_min, self.config.noise.sigma_max,
                self.config.noise.lambda_param, self.config.noise.kappa
            )
            noise = self.noise_sampler.sample_batch(
                batch_size=batch_size,
                shape=x_clean.shape[1:],
                q=q_values,
                device=self.device,
                dtype=x_clean.dtype
            )

        x_noisy = x_clean + sigma.view(-1, 1, 1, 1) * noise

        prediction_target = getattr(self.config.model, 'prediction_target', 'score')
        dual_head = getattr(self.config.model, 'dual_head', False)

        with torch.amp.autocast('cuda'):
            if prediction_target == 'unconditional':
                model_output = self.model(x_noisy)
            else:
                model_output = self.model(x_noisy, level_idx)

            if dual_head:
                score_log, score_qlog = model_output
                loss = self.loss_fn(score_log, score_qlog, x_noisy, x_clean, sigma)
                model_score = score_log
            else:
                model_score = model_output
                loss = self.loss_fn(model_score, x_noisy, x_clean, sigma)

        log_interval = self.config.training.log_interval
        if self.global_step % log_interval == 0:
            with torch.no_grad():
                if dual_head:
                    from tsallis_distributions import TsallisDistribution
                    tsallis_dist = TsallisDistribution()
                    if self.config.noise.algorithm == 'TSMLD':
                        teaching_score = tsallis_dist.teaching_score(
                            x_noisy, x_clean, sigma, self.config.noise.q0
                        )
                    else:
                        q_values = tsallis_dist.q_schedule(
                            sigma, self.config.noise.sigma_min, self.config.noise.sigma_max,
                            self.config.noise.lambda_param, self.config.noise.kappa
                        )
                        teaching_score = tsallis_dist.teaching_score(
                            x_noisy, x_clean, sigma, q_values
                        )
                    error = model_score - teaching_score
                    per_sample_loss = 0.5 * (error ** 2).sum(dim=[1, 2, 3])
                else:
                    per_sample_loss = self.loss_fn.compute_per_sample_loss(
                        model_score, x_noisy, x_clean, sigma
                    )

                mask_min_sigma = torch.isclose(sigma, sigma_min_level, rtol=1e-5)
                if mask_min_sigma.any():
                    loss_min_sigma = per_sample_loss[mask_min_sigma].mean().item()
                else:
                    loss_min_sigma = None
        else:
            loss_min_sigma = None

        self.optimizer.zero_grad()
        self.scaler.scale(loss).backward()

        if self.config.training.gradient_clip is not None:
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.config.training.gradient_clip
            )

        self.scaler.step(self.optimizer)
        self.scaler.update()

        ema_warmup_steps = getattr(self.config.training, 'ema_warmup_steps', 0)
        if self.ema_model is not None:
            if self.global_step >= ema_warmup_steps:

                if not self.ema_model.ready:
                    for name, param in self.model.named_parameters():
                        if param.requires_grad:
                            self.ema_model.shadow[name] = param.data.clone()
                    self.ema_model.ready = True

                self.ema_model.update()

        if self.scheduler is not None:
            self.scheduler.step()

        current_lr = self.optimizer.param_groups[0]['lr']

        metrics = {
            'loss': loss.item(),
            'lr': current_lr,
            'sigma_mean': sigma.mean().item(),
        }
        if q_values is not None:
            metrics['q_mean'] = q_values if isinstance(q_values, float) else q_values.mean().item()

        if loss_min_sigma is not None:
            metrics['loss_min_sigma'] = loss_min_sigma

        if dual_head and hasattr(self.loss_fn, 'get_loss_components'):
            loss_components = self.loss_fn.get_loss_components()
            metrics['loss_log'] = loss_components['loss_log']
            metrics['loss_qlog'] = loss_components['loss_qlog']
            metrics['loss_qlog_scaled'] = loss_components['loss_qlog_scaled']
            metrics['warmup_factor'] = loss_components['warmup_factor']

        return metrics
    
    def sample_images(self, num_samples: int = 16) -> torch.Tensor:
        """Generate sample images with varied initial noise within each checkpoint

        Each checkpoint uses the SAME random seed, so across different steps:
        - Step 1000, 2000, 3000... all use seed 999999
        - This allows comparing training progress from the same starting points

        Within each checkpoint:
        - The 16 samples have DIFFERENT initial noise
        - Because torch.randn creates num_samples different random values
        """

        cpu_rng_state = torch.get_rng_state()
        if torch.cuda.is_available():
            cuda_rng_state = torch.cuda.get_rng_state_all()

        sample_seed = self.config.seed + 999999  
        torch.manual_seed(sample_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(sample_seed)

        current_sampler = self.build_sampler()

        denoise = getattr(self.config.sampling, 'denoise', True)
        samples = current_sampler.sample_batch(
            batch_size=num_samples,
            shape=(self.config.data.channels,
                   self.config.data.image_size,
                   self.config.data.image_size),
            num_steps_per_level=self.config.noise.steps_per_level,
            verbose=False,
            denoise=denoise
        )

        torch.set_rng_state(cpu_rng_state)
        if torch.cuda.is_available():
            torch.cuda.set_rng_state_all(cuda_rng_state)

        return samples

    def compute_head_alignment(self, num_batches: int = 1) -> Dict[str, float]:
        """
        Compute cosine similarity (alignment) between dual heads: s_θ^log and s_θ^(q)

        This metric measures how well the two heads agree on the score direction.
        Healthy training: alignment → 1, frac_negative → 0

        Note: This is only meaningful for vector dual-head mode (Path 1).
        For scalar mode (Path 2), s^(q) = α * s^log is always collinear by design.

        Args:
            num_batches: Number of batches to evaluate (default: 1 for efficiency)

        Returns:
            Dictionary with alignment metrics:
            - align_mean: Overall mean cosine similarity
            - align_frac_neg: Fraction of samples with negative alignment
            - align_sigma_max: Alignment at highest noise level
            - align_sigma_mid: Alignment at middle noise level
            - align_sigma_min: Alignment at lowest noise level
        """

        if not getattr(self.config.model, 'dual_head', False):
            return {}

        dual_head_mode = getattr(self.config.model, 'dual_head_mode', 'vector')
        if dual_head_mode == 'scalar':
            return {}

        self.model.eval()
        device = self.device

        all_align = []
        all_level_idx = []
        all_norm_log = []
        all_norm_q = []

        eps = 1e-12
        tau = 1e-3  

        with torch.no_grad():
            for _ in range(num_batches):

                batch = next(self.infinite_loader)
                if len(batch) == 3:
                    x_clean, _, _ = batch
                else:
                    x_clean, _ = batch
                x_clean = x_clean.to(device)
                batch_size = x_clean.shape[0]

                use_dequantization = getattr(self.config.data, 'use_dequantization', True)
                if use_dequantization:
                    from data_loader import dequantize
                    x_clean = dequantize(x_clean)

                level_idx = torch.randint(0, len(self.sigmas), (batch_size,), device=device)
                sigma = self.sigmas[level_idx]

                if self.config.noise.algorithm == 'TSMLD':
                    q_values = self.config.noise.q0
                else:
                    q_values = self.loss_fn.tsallis_dist.q_schedule(
                        sigma, self.config.noise.sigma_min, self.config.noise.sigma_max,
                        self.config.noise.lambda_param, self.config.noise.kappa
                    )

                noise = self.noise_sampler.sample_batch(
                    batch_size=batch_size,
                    shape=x_clean.shape[1:],
                    q=q_values,
                    device=device,
                    dtype=x_clean.dtype
                )
                x_noisy = x_clean + sigma.view(-1, 1, 1, 1) * noise

                prediction_target = getattr(self.config.model, 'prediction_target', 'score')
                if prediction_target == 'unconditional':
                    score_log, score_q = self.model(x_noisy)
                else:
                    score_log, score_q = self.model(x_noisy, level_idx)

                B = score_log.shape[0]
                v_log = score_log.reshape(B, -1)
                v_q = score_q.reshape(B, -1)

                norm_log_sq = (v_log * v_log).sum(dim=1)
                norm_q_sq = (v_q * v_q).sum(dim=1)
                norm_log = torch.sqrt(norm_log_sq + eps)
                norm_q = torch.sqrt(norm_q_sq + eps)

                dot = (v_log * v_q).sum(dim=1)
                align = dot / (norm_log * norm_q + eps)

                valid_mask = (norm_log > tau) & (norm_q > tau)

                all_align.append(align[valid_mask])
                all_level_idx.append(level_idx[valid_mask])
                all_norm_log.append(norm_log[valid_mask])
                all_norm_q.append(norm_q[valid_mask])

        self.model.train()

        if not all_align:
            return {}

        align_all = torch.cat(all_align)
        level_all = torch.cat(all_level_idx)

        if align_all.numel() == 0:
            return {}

        align_mean = align_all.mean().item()
        frac_neg = (align_all < 0).float().mean().item()

        num_levels = len(self.sigmas)

        range_size = max(1, num_levels // 10)

        def get_align_in_range(start_idx, end_idx):
            """Get alignment for levels in [start_idx, end_idx)"""
            mask = (level_all >= start_idx) & (level_all < end_idx)
            if mask.any():
                return align_all[mask].mean().item()
            return float('nan')

        align_sigma_max = get_align_in_range(0, range_size)

        mid_start = (num_levels - range_size) // 2
        align_sigma_mid = get_align_in_range(mid_start, mid_start + range_size)

        align_sigma_min = get_align_in_range(num_levels - range_size, num_levels)

        return {
            'align_mean': align_mean,
            'align_frac_neg': frac_neg,
            'align_sigma_max': align_sigma_max,
            'align_sigma_mid': align_sigma_mid,
            'align_sigma_min': align_sigma_min,
        }

    def save_checkpoint(self, is_best: bool = False):
        """Save training checkpoint"""
        checkpoint = {
            'epoch': self.epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': self.config.__dict__,
            'best_fid': self.best_fid
        }
        
        if self.ema_model is not None:
            checkpoint['ema_shadow'] = self.ema_model.shadow
        
        if self.scheduler is not None:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
        

        checkpoint_path = os.path.join(
            self.config.checkpoint_dir,
            f'checkpoint_epoch_{self.epoch}_step_{self.global_step}.pt'
        )
        torch.save(checkpoint, checkpoint_path)
        

        if is_best:
            best_path = os.path.join(self.config.checkpoint_dir, 'best_model.pt')
            torch.save(checkpoint, best_path)
        

        latest_path = os.path.join(self.config.checkpoint_dir, 'latest.pt')
        torch.save(checkpoint, latest_path)
        
        print(f"Checkpoint saved: {checkpoint_path}")
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load training checkpoint with support for architecture changes"""

        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)

        self.epoch = checkpoint['epoch']
        self.global_step = checkpoint['global_step']

        saved_state = checkpoint['model_state_dict']
        current_state = self.model.state_dict()

        mismatched_keys = []
        compatible_state = {}

        for key in saved_state:
            if key in current_state:
                if saved_state[key].shape == current_state[key].shape:
                    compatible_state[key] = saved_state[key]
                else:
                    mismatched_keys.append(key)
                    print(f"  Size mismatch for {key}: checkpoint {saved_state[key].shape} vs model {current_state[key].shape}")

                    if 'embed' in key and len(saved_state[key].shape) == 2:
                        old_size = saved_state[key].shape[0]
                        new_size = current_state[key].shape[0]
                        if old_size < new_size:

                            current_state[key][:old_size] = saved_state[key]
                            compatible_state[key] = current_state[key]
                            print(f"    -> Copied first {old_size} rows, rest randomly initialized")
            else:
                print(f"  Key {key} not found in current model, skipping")

        if mismatched_keys:
            print(f"\n⚠️  Found {len(mismatched_keys)} mismatched layers (embedding size changed)")
            print("   These layers will use partial weights from checkpoint + random init")

        self.model.load_state_dict(compatible_state, strict=False)

        if mismatched_keys:
            print("   Resetting optimizer state due to architecture change")
            self.optimizer = self.build_optimizer()
            if self.scheduler is not None:
                self.scheduler = self.build_scheduler()
        else:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            if self.scheduler is not None and 'scheduler_state_dict' in checkpoint:
                self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        self.best_fid = checkpoint.get('best_fid', float('inf'))

        if self.ema_model is not None and 'ema_shadow' in checkpoint:

            for name in checkpoint['ema_shadow']:
                if name in self.ema_model.shadow:
                    if checkpoint['ema_shadow'][name].shape == self.ema_model.shadow[name].shape:
                        self.ema_model.shadow[name] = checkpoint['ema_shadow'][name]

            ema_warmup_steps = getattr(self.config.training, 'ema_warmup_steps', 0)
            if self.global_step >= ema_warmup_steps:
                self.ema_model.ready = True

        print(f"\nCheckpoint loaded from: {checkpoint_path}")
        print(f"Resuming from epoch {self.epoch}, step {self.global_step}")
    
    def train(self):
        """Main training loop (Yang Song style - random sigma sampling, dynamic noise generation)"""
        print("\n" + "="*60)
        print(f"Starting training for {self.config.name}")
        print("="*60)
        print_config(self.config)

        config_path = os.path.join(self.config.output_dir, 'config.json')
        save_config(self.config, config_path)

        print(f"\nTraining configuration:")
        print(f"  Total epochs: {self.config.training.num_epochs}")
        print(f"  Steps per epoch: {len(self.train_loader)}")
        print(f"  Sigma levels: {len(self.sigmas)}")
        print(f"  Noise generation: On-the-fly Element-wise GSM")
        print()

        for epoch in range(self.epoch, self.config.training.num_epochs):
            self.epoch = epoch
            epoch_start_time = time.time()
            epoch_losses = []
            epoch_losses_min_sigma = []

            epoch_losses_log = []
            epoch_losses_qlog = []
            epoch_warmup_factors = []

            pbar = tqdm(
                range(len(self.train_loader)),
                desc=f"Epoch {epoch+1}/{self.config.training.num_epochs}"
            )

            for _ in pbar:

                metrics = self.train_step()

                epoch_losses.append(metrics['loss'])
                if 'loss_min_sigma' in metrics and metrics['loss_min_sigma'] is not None:
                    epoch_losses_min_sigma.append(metrics['loss_min_sigma'])

                if 'loss_log' in metrics:
                    epoch_losses_log.append(metrics['loss_log'])
                    epoch_losses_qlog.append(metrics['loss_qlog_scaled'])  
                    epoch_warmup_factors.append(metrics['warmup_factor'])

                self.global_step += 1

                postfix = {
                    'loss': f"{metrics['loss']:.4e}",
                    'lr': f"{metrics['lr']:.2e}",
                    'step': self.global_step
                }
                if 'loss_min_sigma' in metrics and metrics['loss_min_sigma'] is not None:
                    postfix['loss_σmin'] = f"{metrics['loss_min_sigma']:.4e}"

                if 'loss_log' in metrics:
                    postfix['L_log'] = f"{metrics['loss_log']:.4e}"
                    postfix['L_q'] = f"{metrics['loss_qlog_scaled']:.4e}"  
                    postfix['wu'] = f"{metrics['warmup_factor']:.2f}"
                pbar.set_postfix(postfix)

                if self.global_step % self.config.training.log_interval == 0:

                    self.writer.add_scalar('train/loss', metrics['loss'], self.global_step)
                    self.writer.add_scalar('train/lr', metrics['lr'], self.global_step)
                    self.writer.add_scalar('train/sigma_mean', metrics['sigma_mean'], self.global_step)
                    if 'q_mean' in metrics:
                        self.writer.add_scalar('train/q_mean', metrics['q_mean'], self.global_step)
                    if 'loss_min_sigma' in metrics and metrics['loss_min_sigma'] is not None:
                        self.writer.add_scalar('train/loss_min_sigma', metrics['loss_min_sigma'], self.global_step)

                    if 'loss_log' in metrics:
                        self.writer.add_scalar('train/loss_log', metrics['loss_log'], self.global_step)
                        self.writer.add_scalar('train/loss_qlog', metrics['loss_qlog_scaled'], self.global_step)  
                        self.writer.add_scalar('train/warmup_factor', metrics['warmup_factor'], self.global_step)

                    self._log_to_csv(metrics)

                if self.global_step % self.config.training.sample_interval == 0:
                    with torch.no_grad():
                        samples = self.sample_images(16)
                        sample_path = os.path.join(
                            self.config.sample_dir,
                            f'samples_epoch_{epoch}_step_{self.global_step}.png'
                        )

                        save_image_grid(samples, sample_path, nrow=4, normalize=False)

                if self.global_step % self.config.training.save_interval == 0:
                    self.save_checkpoint()
                    print(f"\n  Checkpoint saved at step {self.global_step}")

            epoch_time = time.time() - epoch_start_time
            avg_loss = np.mean(epoch_losses)
            avg_loss_min_sigma = np.mean(epoch_losses_min_sigma) if epoch_losses_min_sigma else 0.0

            avg_loss_log = np.mean(epoch_losses_log) if epoch_losses_log else 0.0
            avg_loss_qlog = np.mean(epoch_losses_qlog) if epoch_losses_qlog else 0.0
            avg_warmup_factor = np.mean(epoch_warmup_factors) if epoch_warmup_factors else 0.0

            align_metrics = self.compute_head_alignment(num_batches=1)

            print(f"\nEpoch {epoch+1}/{self.config.training.num_epochs} Summary:")
            print(f"  Avg Loss: {avg_loss:.6f}")
            if epoch_losses_min_sigma:
                print(f"  Avg Loss (σ_min): {avg_loss_min_sigma:.6f}")

            if epoch_losses_log:
                print(f"  Avg Loss (log-score): {avg_loss_log:.6f}")
                print(f"  Avg Loss (q-log-score, weighted): {avg_loss_qlog:.6f}")  
                print(f"  Avg Warmup Factor: {avg_warmup_factor:.4f}")

            if align_metrics:
                print(f"  Head Alignment (cos sim):")
                print(f"    Mean: {align_metrics['align_mean']:.4f} | Neg frac: {align_metrics['align_frac_neg']:.4f}")
                print(f"    High-σ: {align_metrics['align_sigma_max']:.4f} | Mid-σ: {align_metrics['align_sigma_mid']:.4f} | Low-σ: {align_metrics['align_sigma_min']:.4f}")
            print(f"  Time: {epoch_time:.1f}s")
            print(f"  Steps: {self.global_step}")

            self.writer.add_scalar('epoch/loss', avg_loss, epoch)
            if epoch_losses_min_sigma:
                self.writer.add_scalar('epoch/loss_min_sigma', avg_loss_min_sigma, epoch)
            self.writer.add_scalar('epoch/time', epoch_time, epoch)

            if epoch_losses_log:
                self.writer.add_scalar('epoch/loss_log', avg_loss_log, epoch)
                self.writer.add_scalar('epoch/loss_qlog', avg_loss_qlog, epoch)
                self.writer.add_scalar('epoch/warmup_factor', avg_warmup_factor, epoch)

            if align_metrics:
                self.writer.add_scalar('epoch/align_mean', align_metrics['align_mean'], epoch)
                self.writer.add_scalar('epoch/align_frac_neg', align_metrics['align_frac_neg'], epoch)
                if not np.isnan(align_metrics['align_sigma_max']):
                    self.writer.add_scalar('epoch/align_sigma_max', align_metrics['align_sigma_max'], epoch)
                if not np.isnan(align_metrics['align_sigma_mid']):
                    self.writer.add_scalar('epoch/align_sigma_mid', align_metrics['align_sigma_mid'], epoch)
                if not np.isnan(align_metrics['align_sigma_min']):
                    self.writer.add_scalar('epoch/align_sigma_min', align_metrics['align_sigma_min'], epoch)

            self._log_epoch_to_csv(
                epoch=epoch + 1,
                steps=self.global_step,
                avg_loss=avg_loss,
                avg_loss_min_sigma=avg_loss_min_sigma,
                epoch_time=epoch_time,
                avg_loss_log=avg_loss_log,
                avg_loss_qlog=avg_loss_qlog,
                avg_warmup_factor=avg_warmup_factor,
                align_metrics=align_metrics
            )

            if self.scheduler is not None:
                self.scheduler.step()

        print("\n" + "="*60)
        print("Training completed!")
        print(f"Best FID: {self.best_fid:.2f}")
        print("="*60)

def main():
    """Main entry point for training"""
    import argparse

    parser = argparse.ArgumentParser(description='Train T(N)SBG model')
    parser.add_argument('--config', type=str, required=True,
                        help='Path to configuration file')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    parser.add_argument('--run-dir', type=str, default=None,
                        help='Path to existing run directory (for resuming in same folder)')
    parser.add_argument('--device', type=str, default=None,
                        help='Device to use (cuda/cpu), overrides config')

    args = parser.parse_args()

    from config import load_config
    config = load_config(args.config)

    if args.device is not None:
        config.device = args.device

    resume_dir = args.run_dir
    if resume_dir is None and args.resume is not None:

        checkpoint_path = Path(args.resume)
        if checkpoint_path.parent.name == 'checkpoints':
            resume_dir = str(checkpoint_path.parent.parent)
            print(f"Auto-detected run directory: {resume_dir}")

    trainer = Trainer(config, resume_dir=resume_dir)

    if args.resume is not None:
        trainer.load_checkpoint(args.resume)

    try:
        trainer.train()
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user")
        print("Saving checkpoint...")
        trainer.save_checkpoint()
        print("Checkpoint saved. Exiting.")
    except Exception as e:
        print(f"\n\nError during training: {e}")
        import traceback
        traceback.print_exc()
        raise

if __name__ == '__main__':
    main()
