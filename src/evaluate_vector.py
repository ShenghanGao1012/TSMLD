"""
Evaluation metrics for generated vector data.

Metrics (following 正常数据集.docx recommendations for non-image vector data):
  1. MMD  - Maximum Mean Discrepancy (primary distributional fidelity metric)
  2. TSTR - Train on Synthetic, Test on Real (downstream utility)
  3. Binary classifier accuracy (two-sample distinguishability; target ≈ 50%)

Additional diagnostics:
  4. Mean error  (element-wise, per feature)
  5. Covariance / correlation matrix error (Frobenius norm)

Usage:
    python evaluate_vector.py \\
        --samples   path/to/samples_step100000.npy \\
        --dataset   uci_har \\
        --data_dir  ./data \\
        --n_real    2000        
        --n_gen     2000        

    python evaluate_vector.py \\
        --run_dir   training_runs/20250607-120000_tsmld_uci_har_... \\
        --dataset   uci_har \\
        --data_dir  ./data
"""

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

def load_uci_real(dataset_name: str, data_dir: str, split: str = 'test'):
    """
    Load real UCI data using the same preprocessing as training.

    Applies the saved QuantileTransformer (qt_transformer.pkl) if present,
    otherwise falls back to z-score standardisation.  All callers ignore the
    last two return values, so the return type is always (X, y, aux1, aux2).
    """
    import pickle
    folder = Path(data_dir) / dataset_name
    X_train = np.load(folder / 'X_train.npy')
    y_train = np.load(folder / 'y_train.npy')

    if split == 'train':
        X, y = X_train, y_train
    else:
        X = np.load(folder / 'X_test.npy')
        y = np.load(folder / 'y_test.npy')

    qt_path = folder / 'qt_transformer.pkl'
    if qt_path.exists():
        with open(qt_path, 'rb') as f:
            qt = pickle.load(f)
        X = np.clip(qt.transform(X), -4.0, 4.0).astype(np.float32)

        mask_path = folder / 'feature_mask.npy'
        if mask_path.exists():
            feat_mask = np.load(mask_path)
            X = X[:, feat_mask]
        return X, y.astype(np.int64), qt, None
    else:

        mean = X_train.mean(axis=0, keepdims=True)
        std  = X_train.std(axis=0, keepdims=True) + 1e-8
        X = ((X - mean) / std).astype(np.float32)
        return X, y.astype(np.int64), mean, std

def _sq_dists(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """
    Pairwise squared Euclidean distances via the identity
        ||a - b||² = ||a||² + ||b||² - 2<a,b>
    Memory: O(n*m), no (n,m,D) tensor materialised.
    """
    Asq = (A ** 2).sum(1, keepdims=True)   
    Bsq = (B ** 2).sum(1, keepdims=True)   
    return np.maximum(Asq + Bsq.T - 2.0 * A @ B.T, 0.0)   

def mmd(X_real: np.ndarray, X_gen: np.ndarray, bandwidths=None) -> float:
    """
    Unbiased MMD² estimator with multi-scale RBF kernel (mixture).

    Memory-efficient: uses matmul instead of (n,m,D) tensor expansion.
    Reference: Gretton et al. (2012), Kernel Two-Sample Test.

    Args:
        X_real: (n, D) real samples
        X_gen:  (m, D) generated samples
        bandwidths: list of RBF bandwidth values; defaults to median heuristic

    Returns:
        MMD² (scalar, >= 0 when well-estimated)
    """
    if bandwidths is None:

        sub  = min(500, len(X_real))
        dmat = np.sqrt(_sq_dists(X_real[:sub], X_real[:sub]))
        med  = float(np.median(dmat[dmat > 0]))
        bandwidths = [med / 2, med, med * 2]

    dAA = _sq_dists(X_real, X_real)
    dBB = _sq_dists(X_gen,  X_gen)
    dAB = _sq_dists(X_real, X_gen)
    n, m = len(X_real), len(X_gen)

    mmd2 = 0.0
    for bw in bandwidths:
        h   = 2.0 * bw ** 2
        Kxx = np.exp(-dAA / h); np.fill_diagonal(Kxx, 0)
        Kyy = np.exp(-dBB / h); np.fill_diagonal(Kyy, 0)
        Kxy = np.exp(-dAB / h)
        mmd2 += Kxx.sum() / (n * (n - 1)) + Kyy.sum() / (m * (m - 1)) - 2 * Kxy.mean()
    return float(mmd2 / len(bandwidths))

class TSClassifier(nn.Module):
    """
    TSTR classifier: input_dim -> 256 -> 256 -> num_classes, no dropout.
    Simple strong baseline for multi-class evaluation.
    """
    def __init__(self, input_dim: int, num_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256), nn.ReLU(),
            nn.Linear(256, 256),       nn.ReLU(),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.net(x)

def train_classifier(
    X_train: np.ndarray,
    y_train: np.ndarray,
    num_classes: int,
    epochs: int = 50,
    batch_size: int = 128,
    lr: float = 1e-3,
    device: str = 'cpu',
) -> TSClassifier:
    """
    Train TSTR classifier (multi-class).
    Architecture: 617 -> 256 -> 128 -> num_classes, Dropout(0.2), 50 epochs.
    """
    Xt = torch.tensor(X_train, dtype=torch.float32)
    yt = torch.tensor(y_train, dtype=torch.long)
    dl = DataLoader(TensorDataset(Xt, yt), batch_size=batch_size, shuffle=True)

    model   = TSClassifier(X_train.shape[1], num_classes).to(device)
    opt     = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    model.train()
    for _ in range(epochs):
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss_fn(model(xb), yb).backward()
            opt.step()

    return model

def evaluate_classifier(
    model: nn.Module,
    X_test: np.ndarray,
    y_test: np.ndarray,
    device: str = 'cpu',
) -> float:
    """Return top-1 accuracy."""
    model.eval()
    Xt = torch.tensor(X_test, dtype=torch.float32).to(device)
    yt = torch.tensor(y_test, dtype=torch.long).to(device)
    with torch.no_grad():
        out   = model(Xt)
        preds = out.argmax(dim=1) if out.dim() > 1 else (out > 0).long()
    return (preds == yt).float().mean().item()

def tstr(
    X_gen: np.ndarray,
    y_gen: np.ndarray,
    X_real_test: np.ndarray,
    y_real_test: np.ndarray,
    num_classes: int,
    device: str = 'cpu',
) -> dict:
    """
    Train on Synthetic, Test on Real (TSTR).
    Classifier: LogisticRegression (lbfgs, max_iter=2000, C=1.0).
    Returns dict with 'acc' (accuracy) and 'f1' (macro-F1).
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    clf = LogisticRegression(max_iter=2000, C=1.0, solver='lbfgs')
    clf.fit(X_gen, y_gen)
    y_pred = clf.predict(X_real_test)
    acc = float((y_pred == y_real_test).mean())
    f1  = float(f1_score(y_real_test, y_pred, average='macro', zero_division=0))
    return {'acc': acc, 'f1': f1}

def assign_labels_nn(
    X_gen: np.ndarray,
    X_real: np.ndarray,
    y_real: np.ndarray,
    k: int = 1
) -> np.ndarray:
    """
    Assign pseudo-labels to generated samples via 1-nearest-neighbour lookup.
    Uses ||a-b||² = ||a||² + ||b||² - 2<a,b> to avoid (Ng, Nr, D) tensor.
    """
    dists = _sq_dists(X_gen, X_real)   
    nn_idx = dists.argmin(axis=1)
    return y_real[nn_idx]

def binary_classifier_accuracy(
    X_real: np.ndarray,
    X_gen: np.ndarray,
    y_real: np.ndarray = None,
    y_gen: np.ndarray = None,
    seed: int = 0,
    test_size: float = 0.3,
) -> float:
    """
    C2ST: train a binary real-vs-generated classifier, report balanced accuracy.

    Classifier : LogisticRegression (lbfgs, max_iter=3000)
    Split      : stratified 70/30 train/test
    Stratify   : (real/fake × class label) when y_real and y_gen are provided,
                 so class-distribution mismatch cannot help the classifier.

    X_real and X_gen must have equal length (class-matched generation).

    Interpretation (balanced accuracy):
        ~0.50  indistinguishable (best)
        0.55-0.60  small distributional gap
        0.60-0.70  noticeable gap
        >0.70  significant gap
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import balanced_accuracy_score

    assert len(X_real) == len(X_gen), (
        f"X_real ({len(X_real)}) and X_gen ({len(X_gen)}) must have equal length"
    )

    n      = len(X_real)
    b_real = np.ones(n,  dtype=np.int64)
    b_gen  = np.zeros(n, dtype=np.int64)

    X_bin = np.concatenate([X_real, X_gen], axis=0).astype(np.float32)
    b_bin = np.concatenate([b_real, b_gen], axis=0)

    if y_real is not None and y_gen is not None:
        class_all = np.concatenate([
            np.asarray(y_real, dtype=np.int64),
            np.asarray(y_gen,  dtype=np.int64),
        ])
        strata = b_bin * 1000 + class_all
    else:
        strata = b_bin

    try:
        X_tr, X_te, b_tr, b_te = train_test_split(
            X_bin, b_bin, test_size=test_size, random_state=seed, stratify=strata
        )
    except ValueError:

        X_tr, X_te, b_tr, b_te = train_test_split(
            X_bin, b_bin, test_size=test_size, random_state=seed, stratify=b_bin
        )

    clf = LogisticRegression(max_iter=3000, solver='lbfgs', n_jobs=-1, random_state=seed)
    clf.fit(X_tr, b_tr)
    b_pred = clf.predict(X_te)
    return float(balanced_accuracy_score(b_te, b_pred))

def moment_errors(X_real: np.ndarray, X_gen: np.ndarray) -> dict:
    """Element-wise mean and covariance/correlation errors."""
    mean_err = float(np.abs(X_real.mean(0) - X_gen.mean(0)).mean())

    Cr = np.cov(X_real.T)
    Cg = np.cov(X_gen.T)
    cov_err = float(np.linalg.norm(Cr - Cg, 'fro'))

    def to_corr(C):
        d = np.sqrt(np.diag(C))
        d[d == 0] = 1.0
        return C / np.outer(d, d)

    corr_err = float(np.linalg.norm(to_corr(Cr) - to_corr(Cg), 'fro'))

    return {'mean_err': mean_err, 'cov_err': cov_err, 'corr_err': corr_err}

def tstr_regression(
    X_gen: np.ndarray,
    y_gen: np.ndarray,
    X_real_test: np.ndarray,
    y_real_test: np.ndarray,
) -> dict:
    """
    Train-on-Synthetic, Test-on-Real for regression.

    All inputs are in QT-normalized space (no inverse transform needed).
    Trains Ridge(alpha=1) on (X_gen, y_gen), evaluates on (X_real_test, y_real_test).

    Returns:
        r2   – R² (higher is better; 1.0 = perfect)
        rmse – root mean squared error in normalized units
        mae  – mean absolute error in normalized units
    """
    from sklearn.linear_model import Ridge
    from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

    reg = Ridge(alpha=1.0)
    reg.fit(X_gen, y_gen)
    y_pred = reg.predict(X_real_test)

    return {
        'r2':   float(r2_score(y_real_test, y_pred)),
        'rmse': float(np.sqrt(mean_squared_error(y_real_test, y_pred))),
        'mae':  float(mean_absolute_error(y_real_test, y_pred)),
    }

def evaluate(
    X_gen: np.ndarray,
    dataset_name: str,
    data_dir: str,
    n_real: int = 2000,
    n_gen: int = 2000,
    device: str = 'cpu',
) -> dict:
    """
    Run all evaluation metrics.

    Args:
        X_gen: (N, D) generated samples (in standardised space)
        dataset_name: 'uci_har' or 'uci_isolet'
        data_dir: root data directory

    Returns:
        Dictionary of metric names → values.
    """

    X_test, y_test, _, _ = load_uci_real(dataset_name, data_dir, split='test')
    X_train, y_train, _, _ = load_uci_real(dataset_name, data_dir, split='train')

    num_classes = int(y_train.max()) + 1

    rng = np.random.RandomState(0)
    idx_r = rng.choice(len(X_test), min(n_real, len(X_test)), replace=False)
    idx_g = rng.choice(len(X_gen),  min(n_gen,  len(X_gen)),  replace=False)
    X_r_sub = X_test[idx_r]
    X_g_sub = X_gen[idx_g]

    results = {}

    print("Computing MMD...")
    results['mmd'] = mmd(X_r_sub, X_g_sub)

    print("Computing TSTR...")
    y_gen_proxy = assign_labels_nn(X_g_sub, X_train, y_train)
    results['tstr_acc'] = tstr(X_g_sub, y_gen_proxy, X_test, y_test,
                                num_classes, device=device)

    print("Computing binary classifier accuracy...")
    results['binary_acc'] = binary_classifier_accuracy(
        X_r_sub, X_g_sub,
        y_real=y_test[idx_r], y_gen=y_gen_proxy,
    )

    print("Computing moment errors...")
    moments = moment_errors(X_r_sub, X_g_sub)
    results.update(moments)

    return results

def find_latest_samples(run_dir: Path) -> Path:
    """Find the most recent samples_step*.npy file in a run directory."""
    files = sorted(run_dir.glob('samples/samples_step*.npy'),
                   key=lambda p: int(p.stem.split('step')[-1]))
    if not files:
        raise FileNotFoundError(f"No sample files found in {run_dir / 'samples'}/")
    return files[-1]

def main():
    parser = argparse.ArgumentParser(description='Evaluate generated vector data')
    parser.add_argument('--samples',  default=None, help='.npy file of generated samples')
    parser.add_argument('--run_dir',  default=None, help='Training run directory (auto-finds latest samples)')
    parser.add_argument('--dataset',  required=True, choices=['uci_har', 'uci_isolet'])
    parser.add_argument('--data_dir', default='./data')
    parser.add_argument('--n_real',   type=int, default=2000)
    parser.add_argument('--n_gen',    type=int, default=2000)
    parser.add_argument('--device',   default='cpu')
    parser.add_argument('--out_json', default=None, help='Optional path to save results as JSON')
    args = parser.parse_args()

    if args.samples is None and args.run_dir is None:
        parser.error('Provide either --samples or --run_dir')

    if args.samples:
        samples_path = Path(args.samples)
    else:
        samples_path = find_latest_samples(Path(args.run_dir))

    print(f"Loading generated samples from: {samples_path}")
    X_gen = np.load(str(samples_path)).astype(np.float32)
    print(f"  Shape: {X_gen.shape}")

    results = evaluate(
        X_gen=X_gen,
        dataset_name=args.dataset,
        data_dir=args.data_dir,
        n_real=args.n_real,
        n_gen=args.n_gen,
        device=args.device,
    )

    print("\n" + "=" * 50)
    print(f"Evaluation Results  ({samples_path.name})")
    print("=" * 50)
    print(f"  MMD2                  : {results['mmd']:.6f}   (lower is better)")
    print(f"  TSTR accuracy         : {results['tstr_acc']*100:.2f}%  (higher is better)")
    print(f"  Binary cls. accuracy  : {results['binary_acc']*100:.2f}%  (target ~50%)")
    print(f"  Mean error            : {results['mean_err']:.6f}")
    print(f"  Cov. error (Frob.)    : {results['cov_err']:.4f}")
    print(f"  Corr. error (Frob.)   : {results['corr_err']:.4f}")
    print("=" * 50)

    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, 'w') as f:
            json.dump({'samples_file': str(samples_path), **results}, f, indent=2)
        print(f"Results saved to {out_path}")

if __name__ == '__main__':
    main()
