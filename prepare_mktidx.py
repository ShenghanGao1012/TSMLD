"""
Prepare univariate equal-weighted market-index windows for the mktidx benchmark.

Equal-weighted market return (R_z space) — identical pipeline to evaluate_ff48.py:
  X (factor space) -> reconstruct per-asset z-scored returns -> EW mean -> (N, L)

Supports both FF48 and FF100 source datasets via --source flag.
Saves to data/mktidx_ff48/ or data/mktidx_ff100/ respectively.

Usage:
  python prepare_mktidx.py --source ff48 --data_dir ./data
  python prepare_mktidx.py --source ff100 --data_dir ./data
"""

import argparse
import sys
from pathlib import Path

import numpy as np

def load_mf(src_dir: Path) -> dict:
    return {
        'beta':  np.load(src_dir / 'mf_beta.npy').astype(np.float32),
        'A_mu':  np.load(src_dir / 'mf_A_mu.npy').astype(np.float32),
        'A_std': np.load(src_dir / 'mf_A_std.npy').astype(np.float32),
    }

def extract_ew_mkt(X: np.ndarray, L: int, n_ch: int, mf: dict) -> np.ndarray:
    """Full reconstruction then EW mean — identical to evaluate_ff48.py."""
    W = X.reshape(-1, L, n_ch)
    A = W * mf['A_std'][None, None, :] + mf['A_mu'][None, None, :]
    m = A[:, :, 0]
    E = A[:, :, 1:]
    Z = m[:, :, None] * mf['beta'][None, None, :] + E   
    return Z.mean(axis=2)                                 

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source',   default='ff48', choices=['ff48', 'ff100'],
                        help='Source dataset to extract market return from')
    parser.add_argument('--data_dir', default='./data')
    args = parser.parse_args()

    src_dir = Path(args.data_dir) / args.source
    out_dir = Path(args.data_dir) / f'mktidx_{args.source}'

    for fname in ('X_train.npy', 'X_test.npy', 'y_train.npy', 'y_test.npy',
                  'mf_beta.npy', 'mf_A_mu.npy', 'mf_A_std.npy', 'window_params.npy'):
        if not (src_dir / fname).exists():
            sys.exit(f"Missing {src_dir / fname}. Run prepare_{args.source}.py first.")

    params = np.load(src_dir / 'window_params.npy')
    L, stride, n_ch = int(params[0]), int(params[1]), int(params[2])
    mf = load_mf(src_dir)
    n_assets = len(mf['beta'])

    print(f"Source: {args.source}  L={L}  n_ch={n_ch}  n_assets={n_assets}")
    print(f"Output: {out_dir}/")
    out_dir.mkdir(parents=True, exist_ok=True)

    mkt_train = None
    for split in ('train', 'test'):
        X = np.load(src_dir / f'X_{split}.npy').astype(np.float32)
        y = np.load(src_dir / f'y_{split}.npy')
        mkt = extract_ew_mkt(X, L, n_ch, mf)
        np.save(out_dir / f'X_{split}.npy', mkt)
        np.save(out_dir / f'y_{split}.npy', y)
        from scipy.stats import kurtosis as _kurt
        tc = np.bincount(y)
        print(f"  {split}: {mkt.shape}  class={tc.tolist()}  "
              f"mean={mkt.mean():.4f}  std={mkt.std():.4f}  "
              f"kurt={_kurt(mkt.flatten(), fisher=True):.2f}")
        if split == 'train':
            mkt_train = mkt

    mu, std = float(mkt_train.mean()), float(mkt_train.std())
    np.save(out_dir / 'zscore_params.npy', np.array([[mu, std]], dtype=np.float32))
    np.save(out_dir / 'window_params.npy', np.array([L, stride, 1], dtype=np.int64))

    print(f"\nSaved to {out_dir}/  (mu={mu:.5f}  std={std:.5f})")

if __name__ == '__main__':
    main()
