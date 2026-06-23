"""
Financial stylized-facts evaluation for FF100 return-window generation.

Evaluation framework (two modes):
  I.  In-distribution: generate with training class prior,
      compare against stratified 20% holdout from training data.
      → Tests whether model learned the training distribution.
  II. OOD / stress test: generate with equal class weights,
      compare against 2020-2024 test set.
      → Tests OOD generalization. Mismatch may reflect market regime shift,
        not model failure — training stats are always shown as reference.

Usage:
    python evaluate_ff100.py --ckpt <path> [--n_gen 2000] [--data_dir ./data]
    python evaluate_ff100.py --ckpt <path> --diag_scale_mkt 0.703 --diag_scale_res 0.262
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent / 'src'))
from train_vector import VectorTrainer
from evaluate_vector import mmd, moment_errors

DATASET = 'ff100'

def load_data(data_dir: str):
    folder = Path(data_dir) / DATASET
    params = np.load(folder / 'window_params.npy')
    L, stride, n_channels = int(params[0]), int(params[1]), int(params[2])
    X_test  = np.load(folder / 'X_test.npy').astype(np.float32)
    y_test  = np.load(folder / 'y_test.npy')  if (folder / 'y_test.npy').exists()  else None
    X_train = np.load(folder / 'X_train.npy').astype(np.float32) if (folder / 'X_train.npy').exists() else None
    y_train = np.load(folder / 'y_train.npy') if (folder / 'y_train.npy').exists() else None
    return X_test, y_test, X_train, y_train, L, n_channels

def load_zscore_params(data_dir: str):
    p = Path(data_dir) / DATASET / 'zscore_params.npy'
    if not p.exists():
        return None
    arr = np.load(p).astype(np.float32)
    return {'mu': arr[:, 0], 'std': arr[:, 1]}

def load_mf_params(data_dir: str):
    folder = Path(data_dir) / DATASET
    if not (folder / 'mf_beta.npy').exists():
        return None
    return {
        'beta':  np.load(folder / 'mf_beta.npy').astype(np.float32),
        'A_mu':  np.load(folder / 'mf_A_mu.npy').astype(np.float32),
        'A_std': np.load(folder / 'mf_A_std.npy').astype(np.float32),
        'c_mkt': float(np.load(folder / 'mf_c_mkt.npy')[0]),
    }

def reconstruct_returns(W_factor: np.ndarray, mf: dict, project: bool = False) -> np.ndarray:
    A = W_factor.copy()
    A = A * mf['A_std'][None, None, :] + mf['A_mu'][None, None, :]
    m = A[:, :, 0]
    E = A[:, :, 1:]
    if project:
        E = E - E.mean(axis=2, keepdims=True)
    return m[:, :, None] * mf['beta'][None, None, :] + E

def to_windows(X: np.ndarray, L: int, n_channels: int) -> np.ndarray:
    return X.reshape(-1, L, n_channels)

def mkt_returns(W: np.ndarray) -> np.ndarray:
    return W.mean(axis=2)

def tail_stats(r: np.ndarray, alpha: float = 0.01) -> dict:
    from scipy.stats import kurtosis, skew
    k = float(kurtosis(r, fisher=True))
    s = float(skew(r))
    var  = float(np.quantile(r, alpha))
    cvar = float(r[r <= var].mean())
    return {'kurtosis': k, 'skewness': s, 'VaR_1pct': var, 'CVaR_1pct': cvar}

def acf_lag(x: np.ndarray, lag: int) -> float:
    n = len(x)
    if n <= lag:
        return float('nan')
    xm = x - x.mean()
    c0 = float((xm * xm).mean())
    if c0 < 1e-12:
        return 0.0
    return float((xm[:n - lag] * xm[lag:]).mean() / c0)

def volatility_clustering(W: np.ndarray, lags=(1, 5, 10, 20)) -> dict:
    r_mkt = mkt_returns(W)
    abs_r = np.abs(r_mkt)
    sq_r  = r_mkt ** 2
    acf_abs, acf_sq = {}, {}
    for lag in lags:
        acf_abs[lag] = float(np.nanmean([acf_lag(abs_r[i], lag) for i in range(len(abs_r))]))
        acf_sq[lag]  = float(np.nanmean([acf_lag(sq_r[i],  lag) for i in range(len(sq_r))]))
    return {'acf_abs': acf_abs, 'acf_sq': acf_sq}

def cross_sectional(W: np.ndarray) -> dict:
    r_daily = W.reshape(-1, W.shape[2])
    C = np.corrcoef(r_daily.T)
    eigvals = np.linalg.eigvalsh(C)
    return {'corr_matrix': C, 'max_eigval': float(eigvals[-1])}

def realised_vol(W: np.ndarray) -> np.ndarray:
    return np.sqrt((W ** 2).mean(axis=(1, 2)))

def _compute_all_stats(W: np.ndarray, mf: dict, n_assets: int) -> dict:
    """Compute full suite of stats on reconstructed-return windows W [n, L, n_assets]."""
    from scipy.stats import kurtosis as sp_kurtosis, skew as sp_skew
    m_flat = mkt_returns(W).flatten()
    ts = tail_stats(m_flat)
    cs = cross_sectional(W)
    vc = volatility_clustering(W)
    beta = mf['beta']
    m_win = W.mean(axis=2)
    common = m_win[:, :, None] * beta[None, None, :]
    resid  = W - common
    var_common = float(common.reshape(-1, n_assets).var(axis=0).sum())
    var_total  = float(W.reshape(-1, n_assets).var(axis=0).sum())
    var_resid  = float(resid.reshape(-1, n_assets).var(axis=0).sum())
    C = cs['corr_matrix']
    n = C.shape[0]
    avg_corr = float((C.sum() - n) / (n * (n - 1)))
    return {
        'kurtosis': ts['kurtosis'],
        'skewness': ts['skewness'],
        'VaR_1pct': ts['VaR_1pct'],
        'CVaR_1pct': ts['CVaR_1pct'],
        'std_mkt': float(m_flat.std()),
        'max_eigval': cs['max_eigval'],
        'avg_pairwise_corr': avg_corr,
        'common_share': var_common / (var_total + 1e-9),
        'var_common': var_common,
        'var_resid': var_resid,
        'acf_abs': vc['acf_abs'],
        'acf_sq': vc['acf_sq'],
        '_corr_matrix': C,
    }

def _stratified_val_split(X: np.ndarray, y: np.ndarray, val_frac: float = 0.2, seed: int = 42):
    """Stratified split: each class contributes val_frac fraction to val set."""
    rng = np.random.RandomState(seed)
    val_idx = []
    for c in np.unique(y):
        c_idx = np.where(y == c)[0]
        n_val = max(1, int(val_frac * len(c_idx)))
        chosen = rng.choice(c_idx, n_val, replace=False)
        val_idx.extend(chosen.tolist())
    val_idx = np.array(val_idx)
    train_idx = np.setdiff1d(np.arange(len(X)), val_idx)
    return X[train_idx], y[train_idx], X[val_idx], y[val_idx]

def _apply_diag_scale(X_g: np.ndarray, L: int, n_channels: int,
                      scale_mkt: float = None, scale_res: float = None) -> np.ndarray:
    if scale_mkt is None and scale_res is None:
        return X_g
    W = to_windows(X_g, L, n_channels).copy()
    if scale_mkt is not None:
        W[:, :, 0] *= scale_mkt
    if scale_res is not None:
        W[:, :, 1:] *= scale_res
    return W.reshape(len(X_g), -1)

SEP  = '-' * 76
SEP2 = '=' * 76

def _row3(label, s_train, s_ref, s_gen, key, fmt='.4f', width=10):
    vtr = f"{s_train[key]:>{width}{fmt}}" if s_train and key in s_train else f"{'—':>{width}}"
    vr  = f"{s_ref[key]:>{width}{fmt}}"
    vg  = f"{s_gen[key]:>{width}{fmt}}"
    err = f"{abs(s_ref[key] - s_gen[key]):>{width}{fmt}}"
    return f"    {label:<35}  {vtr}  {vr}  {vg}  {err}"

def _print_eval_block(section_title: str,
                      label_ref: str, s_ref: dict,
                      label_gen: str, s_gen: dict,
                      s_train: dict,
                      n_ref: int, n_gen: int, n_assets: int):
    print(f"\n{SEP2}")
    print(f"  {section_title}")
    print(f"  n_ref={n_ref}  n_gen={n_gen}  n_assets={n_assets}")
    print(SEP2)
    hdr = f"    {'':35}  {'Train':>10}  {label_ref:>10}  {label_gen:>10}  {'|err(g-r)|':>10}"
    print(hdr)
    print(SEP)
    print(f"  Heavy-tail (equal-weight market return, R_z space)")
    for k in ['kurtosis', 'skewness', 'VaR_1pct', 'CVaR_1pct', 'std_mkt']:
        print(_row3(k, s_train, s_ref, s_gen, k))
    print(SEP)
    print(f"  Cross-sectional dependence")
    print(_row3('max_eigval',        s_train, s_ref, s_gen, 'max_eigval',        '.3f'))
    print(_row3('avg_pairwise_corr', s_train, s_ref, s_gen, 'avg_pairwise_corr', '.4f'))
    print(SEP)
    print(f"  Market-factor variance decomposition (sum over {n_assets} assets)")
    print(_row3('common_share (%)', s_train, s_ref, s_gen, 'common_share', '.4f'))
    print(_row3('var_common',       s_train, s_ref, s_gen, 'var_common',   '.2f'))
    print(_row3('var_resid',        s_train, s_ref, s_gen, 'var_resid',    '.2f'))
    print(SEP)
    print(f"  Volatility clustering (ACF within 21-day window)")
    for lag in [1, 5, 10, 20]:
        ar = s_ref['acf_abs'].get(lag, float('nan'))
        ag = s_gen['acf_abs'].get(lag, float('nan'))
        at = s_train['acf_abs'].get(lag, float('nan')) if s_train else float('nan')
        print(f"    ACF(|r|) lag={lag:<3}  train={at:>7.4f}  {label_ref}={ar:>7.4f}  "
              f"{label_gen}={ag:>7.4f}  |err|={abs(ar-ag):>7.4f}")
    print(SEP)

def run(ckpt_path: str, n_gen: int, data_dir: str,
        clamp_min: float = -25.0, clamp_max: float = 25.0,
        step_size: float = None, steps_per_level: int = None,
        diag_scale_mkt: float = None, diag_scale_res: float = None,
        step_size_mkt: float = None, step_size_res: float = None,
        sigma_max_mkt: float = None, sigma_max_res: float = None,
        sigma_max_res_per_class: list = None):

    ckpt = torch.load(ckpt_path, map_location='cpu')
    cfg  = ckpt['cfg']
    cfg.setdefault('sampling', {})
    cfg['sampling']['clamp_min'] = clamp_min
    cfg['sampling']['clamp_max'] = clamp_max
    if step_size is not None:
        cfg['sampling']['step_size'] = step_size
    if step_size_mkt is not None:
        cfg['sampling']['step_size_mkt'] = step_size_mkt
    if step_size_res is not None:
        cfg['sampling']['step_size_res'] = step_size_res
    if sigma_max_mkt is not None:
        cfg['sampling']['sigma_max_mkt'] = sigma_max_mkt
    if sigma_max_res is not None:
        cfg['sampling']['sigma_max_res'] = sigma_max_res
    if sigma_max_res_per_class is not None:
        cfg['sampling']['sigma_max_res_per_class'] = [float(v) for v in sigma_max_res_per_class]
    if steps_per_level is not None:
        cfg['noise']['steps_per_level'] = steps_per_level

    trainer = VectorTrainer(cfg)
    trainer.load_checkpoint(ckpt_path)
    num_classes = cfg['model'].get('num_classes', 3)

    X_test, y_test, X_train, y_train, L, n_channels = load_data(data_dir)
    mf = load_mf_params(data_dir)
    if cfg.get('data', {}).get('market_factor', None) is False:
        mf = None
    n_assets = len(mf['beta']) if mf is not None else n_channels
    zp = load_zscore_params(data_dir)

    print(f"Data: train={X_train.shape if X_train is not None else 'N/A'}  "
          f"test={X_test.shape}  L={L}  n_ch={n_channels}  n_assets={n_assets}")
    if mf:
        print(f"  Market-factor decomp: c_mkt={mf['c_mkt']:.2f}")
    if diag_scale_mkt or diag_scale_res:
        print(f"  [DIAG] scale: mkt×{diag_scale_mkt or 1.0:.3f}  res×{diag_scale_res or 1.0:.3f}")

    s_train = None
    if X_train is not None and mf is not None:
        print("Computing training-period reference stats …")
        W_train_full = reconstruct_returns(to_windows(X_train, L, n_channels), mf, project=False)
        s_train = _compute_all_stats(W_train_full, mf, n_assets)
        print(f"  Train: kurtosis={s_train['kurtosis']:.3f}  skewness={s_train['skewness']:.3f}"
              f"  std_mkt={s_train['std_mkt']:.4f}  max_eigval={s_train['max_eigval']:.2f}")

    X_val, y_val = None, None
    if X_train is not None and y_train is not None:
        _, _, X_val, y_val = _stratified_val_split(X_train, y_train, val_frac=0.2)
        print(f"  Stratified val split (20%): {X_val.shape[0]} windows  "
              f"class dist={np.bincount(y_val, minlength=num_classes).tolist()}")

    print(f"\n{'-'*60}")
    if y_train is not None:
        train_counts = np.bincount(y_train, minlength=num_classes)
        train_prior = train_counts.astype(float) / train_counts.sum()
    else:
        train_prior = None
    print(f"[I] Generating {n_gen} samples with train class prior: "
          f"{[f'{p:.3f}' for p in train_prior] if train_prior is not None else 'uniform'} …")
    t0 = time.time()
    X_gen_id_t, _ = trainer.sample_vectors(num_samples=n_gen, class_prior=train_prior,
                                            verbose_clamp=True)
    X_gen_id = X_gen_id_t.numpy().astype(np.float32)
    print(f"  Done in {time.time()-t0:.1f}s")
    X_gen_id = _apply_diag_scale(X_gen_id, L, n_channels, diag_scale_mkt, diag_scale_res)

    results_i = {}
    if X_val is not None and mf is not None:
        W_val  = reconstruct_returns(to_windows(X_val,    L, n_channels), mf, project=False)
        W_gen_id = reconstruct_returns(to_windows(X_gen_id, L, n_channels), mf, project=True)
        s_val    = _compute_all_stats(W_val,    mf, n_assets)
        s_gen_id = _compute_all_stats(W_gen_id, mf, n_assets)
        results_i['mmd2'] = float(mmd(X_val, X_gen_id[:len(X_val)]))
        results_i['s_val']    = {k: v for k, v in s_val.items()    if not k.startswith('_')}
        results_i['s_gen_id'] = {k: v for k, v in s_gen_id.items() if not k.startswith('_')}

        _print_eval_block(
            "I. In-distribution  (gen vs 20% train holdout)",
            label_ref="Val20%", s_ref=s_val,
            label_gen="Gen(tr)", s_gen=s_gen_id,
            s_train=s_train,
            n_ref=len(X_val), n_gen=len(X_gen_id), n_assets=n_assets)
        print(f"    MMD2 (z-score space): {results_i['mmd2']:.6f}")

        class_names = {0: 'low-vol', 1: 'normal', 2: 'high-vol'}
        classes = sorted(np.unique(y_val).tolist()) if y_val is not None else []
        for c in classes:
            mask_v = (y_val == c)
            X_vc = X_val[mask_v]
            if len(X_vc) < 10:
                continue
            n_gc = min(len(X_vc) * 2, 600)
            c_labels = np.full(n_gc, c, dtype=np.int64)
            Xg_c, _ = trainer.sample_vectors(num_samples=n_gc, class_labels=c_labels)
            X_gc = _apply_diag_scale(Xg_c.numpy().astype(np.float32), L, n_channels,
                                     diag_scale_mkt, diag_scale_res)
            Wv_c  = reconstruct_returns(to_windows(X_vc, L, n_channels), mf)
            Wg_c  = reconstruct_returns(to_windows(X_gc, L, n_channels), mf, project=True)
            sv_c  = _compute_all_stats(Wv_c, mf, n_assets)
            sg_c  = _compute_all_stats(Wg_c, mf, n_assets)

            if y_train is not None:
                mask_tr_c = (y_train == c)
                Wtr_c = reconstruct_returns(
                    to_windows(X_train[mask_tr_c], L, n_channels), mf)
                str_c = _compute_all_stats(Wtr_c, mf, n_assets)
            else:
                str_c = None
            _print_eval_block(
                f"  I-{c}. In-dist class {c}: {class_names.get(c, f'cls{c}')}",
                label_ref="Val20%", s_ref=sv_c,
                label_gen="Gen", s_gen=sg_c,
                s_train=str_c,
                n_ref=len(X_vc), n_gen=len(X_gc), n_assets=n_assets)

    print(f"\n{'-'*60}")
    equal_prior = np.ones(num_classes) / num_classes
    print(f"[II] Generating {n_gen} samples with equal class prior "
          f"{[f'{p:.3f}' for p in equal_prior]} …")
    t0 = time.time()
    X_gen_ood_t, _ = trainer.sample_vectors(num_samples=n_gen, class_prior=equal_prior)
    X_gen_ood = X_gen_ood_t.numpy().astype(np.float32)
    print(f"  Done in {time.time()-t0:.1f}s")
    X_gen_ood = _apply_diag_scale(X_gen_ood, L, n_channels, diag_scale_mkt, diag_scale_res)

    results_ii = {}
    if mf is not None:
        W_test   = reconstruct_returns(to_windows(X_test,    L, n_channels), mf, project=False)
        W_gen_ood = reconstruct_returns(to_windows(X_gen_ood, L, n_channels), mf, project=True)
        s_test    = _compute_all_stats(W_test,    mf, n_assets)
        s_gen_ood = _compute_all_stats(W_gen_ood, mf, n_assets)
        n_ref_ood = min(len(X_test), len(X_gen_ood))
        results_ii['mmd2'] = float(mmd(X_test[:n_ref_ood], X_gen_ood[:n_ref_ood]))
        results_ii['s_test']    = {k: v for k, v in s_test.items()    if not k.startswith('_')}
        results_ii['s_gen_ood'] = {k: v for k, v in s_gen_ood.items() if not k.startswith('_')}

        _print_eval_block(
            "II. OOD / Stress test  (gen[equal] vs 2020-2024 test)",
            label_ref="Test(OOD)", s_ref=s_test,
            label_gen="Gen(eq)", s_gen=s_gen_ood,
            s_train=s_train,
            n_ref=len(X_test), n_gen=len(X_gen_ood), n_assets=n_assets)
        print(f"    MMD2 (z-score space): {results_ii['mmd2']:.6f}")
        if y_test is not None:
            tc = np.bincount(y_test, minlength=num_classes)
            print(f"    Test class dist: {tc.tolist()}  "
                  f"(prior: {[f'{p:.3f}' for p in tc/tc.sum()]})")
            print(f"    Train class dist: {np.bincount(y_train, minlength=num_classes).tolist()}"
                  if y_train is not None else "")

    import json

    def _serialisable(d):
        out = {}
        for k, v in d.items():
            if isinstance(v, dict):
                out[k] = _serialisable(v)
            elif isinstance(v, (np.floating, float)):
                out[k] = float(v)
            elif isinstance(v, np.ndarray):
                pass  
            else:
                out[k] = v
        return out

    out_path = Path(ckpt_path).parent.parent / f'eval_ff100_{trainer.global_step}.json'
    with open(out_path, 'w') as f:
        json.dump(_serialisable({
            'step': trainer.global_step,
            'in_distribution': results_i,
            'ood_stress': results_ii,
            'train_ref': {k: v for k, v in s_train.items()
                          if not k.startswith('_')} if s_train else {},
        }), f, indent=2)
    print(f"\n  Saved: {out_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt',            required=True)
    parser.add_argument('--n_gen',           type=int,   default=2000)
    parser.add_argument('--data_dir',        default='./data')
    parser.add_argument('--clamp_min',       type=float, default=-25.0)
    parser.add_argument('--clamp_max',       type=float, default=25.0)
    parser.add_argument('--step_size',       type=float, default=None)
    parser.add_argument('--steps_per_level', type=int,   default=None)
    parser.add_argument('--diag_scale_mkt',  type=float, default=None,
                        help='Diagnostic: scale market channel in z-score space before reconstruction')
    parser.add_argument('--diag_scale_res',  type=float, default=None,
                        help='Diagnostic: scale residual channels in z-score space before reconstruction')

    parser.add_argument('--step_size_mkt',   type=float, default=2e-6,
                        help='Market-tower Langevin base step size (default: 2e-6)')
    parser.add_argument('--step_size_res',   type=float, default=5e-9,
                        help='Residual-tower Langevin base step size (default: 5e-9)')
    parser.add_argument('--sigma_max_mkt',   type=float, default=3.0,
                        help='Market-block sigma_max (default: 3.0)')
    parser.add_argument('--sigma_max_res',   type=float, default=None,
                        help='Residual-block sigma_max scalar fallback (default: from config)')
    parser.add_argument('--sigma_max_res_per_class', type=float, nargs=3,
                        metavar=('CLS0', 'CLS1', 'CLS2'),
                        default=[0.75, 0.90, 1.40],
                        help='Per-class residual sigma_max [low-vol normal high-vol] '
                             '(default: 0.75 0.90 1.40)')
    args = parser.parse_args()
    run(args.ckpt, args.n_gen, args.data_dir,
        args.clamp_min, args.clamp_max,
        args.step_size, args.steps_per_level,
        args.diag_scale_mkt, args.diag_scale_res,
        args.step_size_mkt, args.step_size_res,
        args.sigma_max_mkt, args.sigma_max_res,
        args.sigma_max_res_per_class)
