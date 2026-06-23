"""
Generate univariate equal-weighted market-index samples from an FF100 checkpoint.

Pipeline (identical to evaluate_ff48.py / evaluate_ff100.py):
  generated X (factor space, N x L*n_ch)
    -> reconstruct per-asset z-scored returns (N, L, 99)
    -> EW mean across assets (N, L)   <- equal-weighted market index in R_z space

Usage
-----
python gen_mktidx_from_ff100_ckpt.py --ckpt training_runs/<run>/checkpoints/ckpt_final.pt --n_gen 2000

Checkpoints:
  SMLD    : training_runs/20260615-165743_ff100_smld_q1.000_seed42/checkpoints/ckpt_final.pt
  TSMLD q=1.2 : training_runs/20260615-171638_ff100_tsmld_q1.200_seed42/checkpoints/ckpt_final.pt
  TSMLD q=1.35: training_runs/20260615-134900_ff100_tsmld_q1.350_seed42/checkpoints/ckpt_final.pt
  TSMLD q=1.5 : training_runs/20260615-185051_ff100_tsmld_q1.500_seed42/checkpoints/ckpt_final.pt
  TSMLD q=1.65: training_runs/20260615-205959_ff100_tsmld_q1.650_seed42/checkpoints/ckpt_final.pt
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

_ROOT = str(Path(__file__).parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from train_vector import VectorTrainer
from evaluate_vector import mmd
from baselines.mktidx.evaluate import compute_stats, print_eval_block

def _load_mf(folder: Path) -> dict:
    return {
        'beta':  np.load(folder / 'mf_beta.npy').astype(np.float32),
        'A_mu':  np.load(folder / 'mf_A_mu.npy').astype(np.float32),
        'A_std': np.load(folder / 'mf_A_std.npy').astype(np.float32),
    }

def extract_ew_mkt(X: np.ndarray, L: int, n_ch: int, mf: dict) -> np.ndarray:
    """
    Full reconstruction then EW mean.
    X : (N, L*n_ch)  normalised factor windows
    Returns (N, L)   equal-weighted market return in R_z (asset-z-score) space
    """
    W = X.reshape(-1, L, n_ch)
    A = W * mf['A_std'][None, None, :] + mf['A_mu'][None, None, :]
    m = A[:, :, 0]
    E = A[:, :, 1:]
    Z = m[:, :, None] * mf['beta'][None, None, :] + E   
    return Z.mean(axis=2)                                 

def load_ff100_mkt_windows(data_dir: str, split: str):
    """Load FF100 X_{split}, reconstruct EW market return (N, L) + class labels."""
    folder = Path(data_dir) / 'ff100'
    params = np.load(folder / 'window_params.npy')
    L, _, n_ch = int(params[0]), int(params[1]), int(params[2])
    X  = np.load(folder / f'X_{split}.npy').astype(np.float32)
    y  = np.load(folder / f'y_{split}.npy')
    mf = _load_mf(folder)
    return extract_ew_mkt(X, L, n_ch, mf), y, L, n_ch, mf

def _stratified_split(mkt, y, val_frac=0.2, seed=0):
    """Stratified 20% holdout — exactly [291, 874, 291] per class."""
    rng = np.random.RandomState(seed)
    val_idx, train_idx = [], []
    for c in np.unique(y):
        cidx = np.where(y == c)[0]
        n_val = max(1, int(len(cidx) * val_frac))
        perm  = rng.permutation(len(cidx))
        val_idx.extend(cidx[perm[:n_val]])
        train_idx.extend(cidx[perm[n_val:]])
    return mkt[train_idx], mkt[val_idx]

def run(ckpt_path: str, n_gen: int = 2000, data_dir: str = './data',
        class_prior=None, step_size_mkt: float = None,
        step_size_res: float = None, sigma_max_mkt: float = None,
        sigma_max_res: float = None,
        sigma_max_res_per_class: list = None):

    ckpt = torch.load(ckpt_path, map_location='cpu')
    cfg  = ckpt['cfg']

    cfg.setdefault('sampling', {})
    for k, v in [('step_size_mkt', step_size_mkt), ('step_size_res', step_size_res),
                 ('sigma_max_mkt', sigma_max_mkt),  ('sigma_max_res', sigma_max_res)]:
        if v is not None:
            cfg['sampling'][k] = v
    if sigma_max_res_per_class is not None:
        cfg['sampling']['sigma_max_res_per_class'] = [float(v) for v in sigma_max_res_per_class]

    trainer = VectorTrainer(cfg)
    trainer.load_checkpoint(ckpt_path)

    alg  = cfg.get('noise', {}).get('algorithm', '?').upper()
    name = cfg.get('name', Path(ckpt_path).parent.parent.name)

    mkt_all,  y_all,      L, n_ch, mf = load_ff100_mkt_windows(data_dir, 'train')
    mkt_test, y_test_arr, *_           = load_ff100_mkt_windows(data_dir, 'test')

    mkt_train, mkt_val = _stratified_split(mkt_all, y_all, val_frac=0.2, seed=0)
    print(f"\nData: train={mkt_train.shape}  val={mkt_val.shape}  test={mkt_test.shape}")
    print(f"Model: {alg}  ckpt={Path(ckpt_path).parent.parent.name}")

    nc = cfg['model'].get('num_classes', 3)
    train_prior = (np.array(class_prior) if class_prior is not None
                   else np.bincount(y_all, minlength=nc).astype(float) / len(y_all))
    test_prior  = np.bincount(y_test_arr, minlength=nc).astype(float) / len(y_test_arr)
    print(f"Train prior: {train_prior.round(3).tolist()}")
    print(f"Test prior:  {test_prior.round(3).tolist()}")

    print(f"\n[I]  Generating {n_gen} samples with train prior ...")
    t0 = time.time()
    X_gen_t, _ = trainer.sample_vectors(num_samples=n_gen, class_prior=train_prior)
    mkt_gen_id = extract_ew_mkt(X_gen_t.numpy().astype(np.float32), L, n_ch, mf)
    print(f"  Done in {time.time()-t0:.1f}s  shape={mkt_gen_id.shape}")

    print(f"\n[II] Generating {n_gen} samples with test prior ...")
    t0 = time.time()
    X_gen2_t, _ = trainer.sample_vectors(num_samples=n_gen, class_prior=test_prior)
    mkt_gen_ood = extract_ew_mkt(X_gen2_t.numpy().astype(np.float32), L, n_ch, mf)
    print(f"  Done in {time.time()-t0:.1f}s")

    s_train = compute_stats(mkt_train)
    s_val   = compute_stats(mkt_val)
    s_test  = compute_stats(mkt_test)
    s_id    = compute_stats(mkt_gen_id)
    s_ood   = compute_stats(mkt_gen_ood)

    n_mmd = min(len(mkt_val), len(mkt_gen_id))
    mmd2_id  = float(mmd(mkt_val[:n_mmd],  mkt_gen_id[:n_mmd]))
    n_mmd2 = min(len(mkt_test), len(mkt_gen_ood))
    mmd2_ood = float(mmd(mkt_test[:n_mmd2], mkt_gen_ood[:n_mmd2]))

    print_eval_block(
        f"I. In-distribution [{alg}] (gen[train prior] vs stratified 20% holdout)",
        s_ref=s_val, s_gen=s_id, label_ref='Val20%', label_gen=alg,
        s_train=s_train, n_ref=len(mkt_val), n_gen=len(mkt_gen_id))
    print(f"  MMD2 (R_z space): {mmd2_id:.6f}")

    print_eval_block(
        f"II. OOD / Stress test [{alg}] (gen[test prior] vs 2020-2024)",
        s_ref=s_test, s_gen=s_ood, label_ref='Test', label_gen=alg,
        s_train=s_train, n_ref=len(mkt_test), n_gen=len(mkt_gen_ood))
    print(f"  MMD2 (R_z space): {mmd2_ood:.6f}")

    ckpt_dir = Path(ckpt_path).parent
    out_json = ckpt_dir / f'eval_mktidx_{trainer.global_step}.json'

    def _ser(d):
        return {k: ({str(kk): float(vv) for kk, vv in v.items()}
                    if isinstance(v, dict) else float(v))
                for k, v in d.items()}

    with open(out_json, 'w') as f:
        json.dump({'step': trainer.global_step, 'algorithm': alg, 'name': name,
                   'in_dist': {'s_val': _ser(s_val), 's_gen_id': _ser(s_id),
                               'mmd2': mmd2_id},
                   'ood':     {'s_test': _ser(s_test), 's_gen_ood': _ser(s_ood),
                               'mmd2': mmd2_ood},
                   'train_ref': _ser(s_train)}, f, indent=2)
    print(f"\n  Results saved: {out_json}")

    np.save(ckpt_dir / f'mktidx_gen_id_{trainer.global_step}.npy', mkt_gen_id)
    np.save(ckpt_dir / f'mktidx_gen_ood_{trainer.global_step}.npy', mkt_gen_ood)
    print(f"  Generated windows saved")

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt',     required=True)
    p.add_argument('--n_gen',    type=int,   default=2000)
    p.add_argument('--data_dir', default='./data')
    p.add_argument('--step_size_mkt',           type=float, default=None)
    p.add_argument('--step_size_res',           type=float, default=None)
    p.add_argument('--sigma_max_mkt',           type=float, default=None)
    p.add_argument('--sigma_max_res',           type=float, default=None)
    p.add_argument('--sigma_max_res_per_class', type=float, nargs=3, default=None)
    args = p.parse_args()
    run(args.ckpt, args.n_gen, args.data_dir,
        step_size_mkt=args.step_size_mkt, step_size_res=args.step_size_res,
        sigma_max_mkt=args.sigma_max_mkt, sigma_max_res=args.sigma_max_res,
        sigma_max_res_per_class=args.sigma_max_res_per_class)
