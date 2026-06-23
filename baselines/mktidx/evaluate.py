"""
Univariate stylized-facts evaluation for the market-index (L=21) benchmark.

Metrics (no cross-sectional metrics):
  - thick tails   : kurtosis, skewness, std
  - downside risk : VaR_1pct, CVaR_1pct
  - ACF of |r|    : lags 1, 5, 10, 20  (volatility clustering)
  - ACF of r²     : lags 1, 5, 10, 20  (GARCH effect)
  - ACF of r      : lags 1, 5, 10       (should be ~0 under efficiency)
  - leverage      : cross-corr corr(r_t, |r_{t+k}|) for k=1,5 (negative = leverage)

All ACF / leverage figures are computed per-window and averaged.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_ROOT = str(Path(__file__).parent.parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

def _mmd(X_real: np.ndarray, X_gen: np.ndarray) -> float:
    """Thin wrapper — imports evaluate_vector.mmd lazily to avoid circular deps."""
    try:
        import sys as _sys
        from pathlib import Path as _Path
        _src = str(_Path(__file__).parent.parent.parent / 'src')
        if _src not in _sys.path:
            _sys.path.insert(0, _src)
        from evaluate_vector import mmd as _mmd_fn
        return float(_mmd_fn(X_real, X_gen))
    except Exception:
        return float('nan')

def _acf_vectorised(X: np.ndarray, lag: int) -> np.ndarray:
    """Per-window autocorrelation at a given lag. X: (N, L) → (N,)."""
    N, L = X.shape
    if L <= lag:
        return np.full(N, np.nan)
    xm    = X - X.mean(axis=1, keepdims=True)
    c0    = (xm ** 2).sum(axis=1)                  
    ck    = (xm[:, :L-lag] * xm[:, lag:]).sum(axis=1)
    return ck / (c0 + 1e-12)

def _leverage_vectorised(X: np.ndarray, lag: int) -> np.ndarray:
    """Per-window corr(r_t, |r_{t+lag}|). X: (N, L) → (N,)."""
    N, L = X.shape
    if L <= lag:
        return np.full(N, np.nan)
    r    = X[:, :L-lag]
    ar   = np.abs(X[:, lag:])
    rm   = r  - r.mean(axis=1, keepdims=True)
    arm  = ar - ar.mean(axis=1, keepdims=True)
    num  = (rm * arm).sum(axis=1)
    den  = np.sqrt((rm**2).sum(axis=1) * (arm**2).sum(axis=1)) + 1e-12
    return num / den

def compute_stats(X: np.ndarray,
                  lag_list: tuple = (1, 5, 10, 20)) -> dict:
    """
    Compute univariate stylized-fact statistics.

    Parameters
    ----------
    X : (N, L)  generated or real windows (z-scored return space)

    Returns
    -------
    dict with keys: std, kurtosis, skewness, VaR_1pct, CVaR_1pct,
                    acf_abs, acf_sq, acf_ret (each a dict lag→float),
                    leverage_1, leverage_5
    """
    from scipy.stats import kurtosis as sp_kurt, skew as sp_skew

    flat = X.flatten()

    stats = {
        'std':      float(flat.std()),
        'kurtosis': float(sp_kurt(flat, fisher=True)),
        'skewness': float(sp_skew(flat)),
        'VaR_1pct': float(np.quantile(flat, 0.01)),
    }
    var = stats['VaR_1pct']
    stats['CVaR_1pct'] = float(flat[flat <= var].mean()) if (flat <= var).any() else var

    stats['acf_abs'] = {}
    stats['acf_sq']  = {}
    stats['acf_ret'] = {}
    Xabs = np.abs(X)
    Xsq  = X ** 2
    for lag in lag_list:
        stats['acf_abs'][lag] = float(np.nanmean(_acf_vectorised(Xabs, lag)))
        stats['acf_sq'][lag]  = float(np.nanmean(_acf_vectorised(Xsq,  lag)))
        stats['acf_ret'][lag] = float(np.nanmean(_acf_vectorised(X,    lag)))

    stats['leverage_1'] = float(np.nanmean(_leverage_vectorised(X, 1)))
    stats['leverage_5'] = float(np.nanmean(_leverage_vectorised(X, 5)))

    return stats

SEP = '-' * 68

def print_eval_block(title: str,
                     s_ref: dict, s_gen: dict,
                     label_ref: str = 'Ref',
                     label_gen: str = 'Gen',
                     s_train: dict = None,
                     n_ref: int = 0, n_gen: int = 0):
    print(f"\n{SEP}")
    print(f"  {title}")
    print(f"  n_ref={n_ref}  n_gen={n_gen}")
    print(SEP)

    def _row(name, key, fmt='.4f'):
        vt  = f"{s_train[key]:{fmt}}" if (s_train and key in s_train) else '   n/a  '
        vr  = f"{s_ref[key]:{fmt}}"   if key in s_ref   else '   n/a  '
        vg  = f"{s_gen[key]:{fmt}}"   if key in s_gen   else '   n/a  '
        err = (f"{abs(s_ref[key]-s_gen[key]):{fmt}}"
               if (key in s_ref and key in s_gen) else '   n/a  ')
        print(f"  {name:<22} train={vt}  {label_ref}={vr}  {label_gen}={vg}"
              f"  |err|={err}")

    print(f"  {'--- Tail / distribution ---'}")
    _row('std',       'std')
    _row('kurtosis',  'kurtosis')
    _row('skewness',  'skewness')
    _row('VaR 1%',    'VaR_1pct')
    _row('CVaR 1%',   'CVaR_1pct')
    print(SEP)
    print(f"  {'--- Volatility clustering (ACF of |r|) ---'}")
    for lag in (1, 5, 10, 20):
        vt  = f"{s_train['acf_abs'][lag]:.4f}" if (s_train and lag in s_train.get('acf_abs', {})) else '   n/a  '
        vr  = f"{s_ref['acf_abs'][lag]:.4f}"   if lag in s_ref.get('acf_abs', {})  else '   n/a  '
        vg  = f"{s_gen['acf_abs'][lag]:.4f}"   if lag in s_gen.get('acf_abs', {})  else '   n/a  '
        err = (f"{abs(s_ref['acf_abs'][lag]-s_gen['acf_abs'][lag]):.4f}"
               if (lag in s_ref.get('acf_abs', {}) and lag in s_gen.get('acf_abs', {}))
               else '   n/a  ')
        print(f"  ACF(|r|) lag={lag:<3}          train={vt}  {label_ref}={vr}  "
              f"{label_gen}={vg}  |err|={err}")
    print(SEP)
    print(f"  {'--- GARCH effect (ACF of r²) ---'}")
    for lag in (1, 5, 10, 20):
        vr  = f"{s_ref['acf_sq'][lag]:.4f}"  if lag in s_ref.get('acf_sq', {}) else '   n/a  '
        vg  = f"{s_gen['acf_sq'][lag]:.4f}"  if lag in s_gen.get('acf_sq', {}) else '   n/a  '
        err = (f"{abs(s_ref['acf_sq'][lag]-s_gen['acf_sq'][lag]):.4f}"
               if (lag in s_ref.get('acf_sq', {}) and lag in s_gen.get('acf_sq', {}))
               else '   n/a  ')
        print(f"  ACF(r²)  lag={lag:<3}          {label_ref}={vr}  {label_gen}={vg}"
              f"  |err|={err}")
    print(SEP)
    print(f"  {'--- Return autocorrelation (should be ~0) ---'}")
    for lag in (1, 5, 10):
        vr  = f"{s_ref['acf_ret'][lag]:.4f}"  if lag in s_ref.get('acf_ret', {}) else '   n/a  '
        vg  = f"{s_gen['acf_ret'][lag]:.4f}"  if lag in s_gen.get('acf_ret', {}) else '   n/a  '
        print(f"  ACF(r)   lag={lag:<3}          {label_ref}={vr}  {label_gen}={vg}")
    print(SEP)
    print(f"  {'--- Leverage effect  corr(r_t, |r_{t+k}|) ---'}")
    for k in (1, 5):
        key = f'leverage_{k}'
        vt  = f"{s_train[key]:.4f}" if (s_train and key in s_train) else '   n/a  '
        vr  = f"{s_ref[key]:.4f}"   if key in s_ref  else '   n/a  '
        vg  = f"{s_gen[key]:.4f}"   if key in s_gen  else '   n/a  '
        err = (f"{abs(s_ref[key]-s_gen[key]):.4f}"
               if (key in s_ref and key in s_gen) else '   n/a  ')
        print(f"  leverage k={k}           train={vt}  {label_ref}={vr}  "
              f"{label_gen}={vg}  |err|={err}")
    print(SEP)

def _stratified_split(X: np.ndarray, y: np.ndarray, val_frac: float = 0.2, seed: int = 0):
    """Stratified holdout: take val_frac from each class. Returns X_train, X_val."""
    rng = np.random.RandomState(seed)
    classes = np.unique(y)
    val_idx, train_idx = [], []
    for c in classes:
        cidx = np.where(y == c)[0]
        n_val = max(1, int(len(cidx) * val_frac))
        perm = rng.permutation(len(cidx))
        val_idx.extend(cidx[perm[:n_val]])
        train_idx.extend(cidx[perm[n_val:]])
    return X[train_idx], X[val_idx]

def avg_stats(stats_list: list) -> dict:
    """Average a list of compute_stats dicts (for multi-seed evaluation)."""
    result = {}
    for key in stats_list[0]:
        if isinstance(stats_list[0][key], dict):
            result[key] = {
                lag: float(np.mean([s[key][lag] for s in stats_list]))
                for lag in stats_list[0][key]
            }
        else:
            result[key] = float(np.mean([s[key] for s in stats_list]))
    return result

def load_mktidx_windows(data_dir: str = './data', source: str = 'ff48'):
    """
    Parameters
    ----------
    source : 'ff48' or 'ff100'  — selects data/mktidx_ff48/ or data/mktidx_ff100/

    Returns
    -------
    X_train : (N_train, L)   80% stratified holdout by class
    X_val   : (N_val,   L)   20% stratified holdout — [291, 874, 291] per class
    X_test  : (N_test,  L)
    meta    : dict with 'L', 'mu', 'std', 'source'
    """
    folder = Path(data_dir) / f'mktidx_{source}'
    X_all  = np.load(folder / 'X_train.npy').astype(np.float32)
    y_all  = np.load(folder / 'y_train.npy')
    X_test = np.load(folder / 'X_test.npy' ).astype(np.float32)
    params = np.load(folder / 'window_params.npy')
    L      = int(params[0])
    zs     = np.load(folder / 'zscore_params.npy')
    mu, std = float(zs[0, 0]), float(zs[0, 1])

    X_train, X_val = _stratified_split(X_all, y_all, val_frac=0.2, seed=0)

    meta = {'L': L, 'mu': mu, 'std': std, 'source': source}
    return X_train, X_val, X_test, meta

def evaluate_baseline(name: str,
                      X_gen: np.ndarray,
                      X_val: np.ndarray,
                      X_test: np.ndarray,
                      X_train_full: np.ndarray,
                      meta: dict,
                      save_dir: str | None = None) -> dict:
    """
    Evaluate generated windows against val (in-dist) and test (OOD) sets.

    Both X_gen_id and X_gen are the same samples for unconditional models
    (no class-prior switching needed).
    """
    s_train = compute_stats(X_train_full)
    s_val   = compute_stats(X_val)
    s_test  = compute_stats(X_test)
    s_gen   = compute_stats(X_gen)

    n_id  = min(len(X_val),  len(X_gen))
    n_ood = min(len(X_test), len(X_gen))
    mmd2_id  = _mmd(X_val[:n_id],   X_gen[:n_id])
    mmd2_ood = _mmd(X_test[:n_ood], X_gen[:n_ood])

    print_eval_block(
        f"I. In-distribution  [{name}]  (gen vs stratified 20% holdout)",
        s_ref=s_val, s_gen=s_gen,
        label_ref='Val20%', label_gen=name[:8],
        s_train=s_train,
        n_ref=len(X_val), n_gen=len(X_gen),
    )
    print(f"  MMD2 (R_z space): {mmd2_id:.6f}")

    print_eval_block(
        f"II. OOD / Stress test  [{name}]  (gen vs 2020-2024 test)",
        s_ref=s_test, s_gen=s_gen,
        label_ref='Test', label_gen=name[:8],
        s_train=s_train,
        n_ref=len(X_test), n_gen=len(X_gen),
    )
    print(f"  MMD2 (R_z space): {mmd2_ood:.6f}")

    results = {
        'name': name,
        'mmd2_id': mmd2_id, 'mmd2_ood': mmd2_ood,
        'gen':  {k: (v if not isinstance(v, dict)
                     else {str(kk): vv for kk, vv in v.items()})
                 for k, v in s_gen.items()},
        'val':  {k: (v if not isinstance(v, dict)
                     else {str(kk): vv for kk, vv in v.items()})
                 for k, v in s_val.items()},
        'test': {k: (v if not isinstance(v, dict)
                     else {str(kk): vv for kk, vv in v.items()})
                 for k, v in s_test.items()},
    }

    if save_dir is not None:
        import json
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        safe = name.lower().replace(' ', '_').replace('-', '')
        with open(Path(save_dir) / f'eval_{safe}.json', 'w') as f:
            json.dump(results, f, indent=2)
        print(f"  Saved: {Path(save_dir) / f'eval_{safe}.json'}")

    return results
