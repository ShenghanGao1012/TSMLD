"""
Train and evaluate baselines for the univariate market-index (L=21) benchmark.

Methods
-------
  bootstrap   Empirical resampling (block bootstrap)
  quantgans   TCN-GAN (PyTorch, causal dilated convolutions; Wiese et al. 2020)
  finggan     LSTM-GAN (PyTorch; Fin-GAN / ForGAN spirit; Takahashi et al. 2019)

Usage
-----
python baselines/mktidx/run_baselines.py --method bootstrap
python baselines/mktidx/run_baselines.py --method quantgans --quantgans_iter 5000 --n_filters 32 --latent_dim 16
python baselines/mktidx/run_baselines.py --method finggan   --finggan_iter 5000 --hidden_dim 128 --latent_dim 64
python baselines/mktidx/run_baselines.py --method all       --n_gen 2000
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

_ROOT = str(Path(__file__).parent.parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from baselines.mktidx.evaluate import load_mktidx_windows, evaluate_baseline

class _Bootstrap:
    def __init__(self):
        self._X = None

    def fit(self, X):
        self._X = X.copy()

    def sample(self, n, seed=None):
        rng = np.random.RandomState(seed)
        idx = rng.choice(len(self._X), size=n, replace=True)
        return self._X[idx]

def _build(method: str, args, L: int):
    if method == 'bootstrap':
        return _Bootstrap(), 'Bootstrap'

    if method == 'quantgans':
        from baselines.mktidx.quantgans_wrapper import QuantGANsWrapper
        return QuantGANsWrapper(
            L=L,
            latent_dim=args.latent_dim,
            n_filters=args.n_filters,
            kernel_size=2,
            iterations=args.quantgans_iter,
            n_critic=5,
            batch_size=args.batch_size,
            lr=args.lr,
            lambda_gp=10.0,
            device=args.device,
        ), 'QuantGANs'

    if method == 'finggan':
        from baselines.mktidx.finggan_wrapper import FinGANWrapper
        return FinGANWrapper(
            L=L,
            latent_dim=args.latent_dim,
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
            iterations=args.finggan_iter,
            n_critic=5,
            batch_size=args.batch_size,
            lr=args.lr,
            lambda_gp=10.0,
            device=args.device,
        ), 'Fin-GAN'

    raise ValueError(f"Unknown method: {method}")

def run_one(method, args, X_train, X_val, X_test, X_train_full, meta):
    L = meta['L']
    model, display_name = _build(method, args, L)

    print(f"\n{'='*68}")
    print(f"  {display_name}")
    print(f"{'='*68}")

    t0 = time.time()
    model.fit(X_train)
    print(f"  Fit time: {time.time()-t0:.1f}s")

    t0 = time.time()
    X_gen = model.sample(args.n_gen, seed=42)
    print(f"  Sample time: {time.time()-t0:.1f}s  shape={X_gen.shape}")

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    np.save(save_dir / f'{method}_gen.npy', X_gen)

    results = evaluate_baseline(
        name=display_name,
        X_gen=X_gen,
        X_val=X_val,
        X_test=X_test,
        X_train_full=X_train_full,
        meta=meta,
        save_dir=str(save_dir),
    )
    return results

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--method', default='all',
                   choices=['all', 'bootstrap', 'quantgans', 'finggan'])
    p.add_argument('--source',    default='ff48', choices=['ff48', 'ff100'],
                   help='Which dataset market return to use (mktidx_ff48 or mktidx_ff100)')
    p.add_argument('--data_dir',  default='./data')
    p.add_argument('--n_gen',     type=int,   default=2000)
    p.add_argument('--device',    default='cuda')
    p.add_argument('--save_dir',  default=None,
                   help='Default: ./baselines/results/mktidx_<source>')

    p.add_argument('--quantgans_iter', type=int,   default=5000)
    p.add_argument('--n_filters',      type=int,   default=32)
    p.add_argument('--latent_dim',     type=int,   default=16)

    p.add_argument('--finggan_iter',   type=int,   default=5000)
    p.add_argument('--hidden_dim',     type=int,   default=128)
    p.add_argument('--num_layers',     type=int,   default=2)

    p.add_argument('--batch_size',     type=int,   default=256)
    p.add_argument('--lr',             type=float, default=1e-4)
    args = p.parse_args()
    if args.save_dir is None:
        args.save_dir = f'./baselines/results/mktidx_{args.source}'

    print(f"Loading mktidx data (source={args.source}) ...")
    X_train, X_val, X_test, meta = load_mktidx_windows(args.data_dir, source=args.source)
    X_train_full = np.concatenate([X_train, X_val], axis=0)
    print(f"  X_train={X_train.shape}  X_val={X_val.shape}  X_test={X_test.shape}")
    print(f"  L={meta['L']}  mu={meta['mu']:.5f}  std={meta['std']:.5f}")

    methods = (['bootstrap', 'quantgans', 'finggan']
               if args.method == 'all' else [args.method])

    all_results = {}
    for m in methods:
        try:
            r = run_one(m, args, X_train, X_val, X_test, X_train_full, meta)
            all_results[m] = r
        except Exception as e:
            print(f"\n  [{m}] FAILED: {e}")
            import traceback; traceback.print_exc()

    print(f"\n{'='*68}")
    print("  Summary  (val holdout stats)")
    print(f"{'='*68}")
    for m, r in all_results.items():
        g = r.get('gen', {})
        print(f"  {r['name']:<14}  kurt={g.get('kurtosis', float('nan')):>6.3f}  "
              f"CVaR={g.get('CVaR_1pct', float('nan')):>7.4f}  "
              f"ACF|r|[1]={g.get('acf_abs', {}).get('1', float('nan')):>7.4f}  "
              f"lev_1={g.get('leverage_1', float('nan')):>7.4f}")

if __name__ == '__main__':
    main()
