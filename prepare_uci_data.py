"""
Download and prepare UCI HAR and UCI ISOLET datasets.

Run once before training:
    python prepare_uci_data.py --dataset uci_har    --data_dir ./data
    python prepare_uci_data.py --dataset uci_isolet --data_dir ./data
    python prepare_uci_data.py --dataset all        --data_dir ./data

Output structure:
    data/uci_har/
        X_train.npy   (7352, 561)  float32, raw (standardised at load time)
        y_train.npy   (7352,)      int64, labels 0-5
        X_test.npy    (2947, 561)
        y_test.npy    (2947,)
    data/uci_isolet/
        X_train.npy   (6238, 617)  float32
        y_train.npy   (6238,)      int64, labels 0-25
        X_test.npy    (1559, 617)
        y_test.npy    (1559,)

Note: raw features are saved without standardisation here;
      standardisation (zero-mean, unit-variance per feature) is applied
      inside get_uci_datasets() in data_loader.py.
"""

import argparse
import io
import os
import zipfile
from pathlib import Path

import numpy as np
import urllib.request

UCI_HAR_URL = (
    'https://archive.ics.uci.edu/ml/machine-learning-databases/'
    '00240/UCI%20HAR%20Dataset.zip'
)

def _load_txt(path: Path) -> np.ndarray:
    """Load a space-delimited text file as float32 array."""
    return np.loadtxt(str(path), dtype=np.float32)

def prepare_uci_har(data_dir: Path, force: bool = False):
    out = data_dir / 'uci_har'
    if not force and (out / 'X_train.npy').exists():
        print(f"[UCI HAR] Already prepared at {out}. Use --force to re-download.")
        return

    print("[UCI HAR] Downloading...")
    zip_bytes, _ = urllib.request.urlretrieve(UCI_HAR_URL)
    print(f"[UCI HAR] Downloaded to {zip_bytes}. Extracting...")

    with zipfile.ZipFile(zip_bytes) as zf:

        def read_zip(name):
            with zf.open(name) as f:
                return np.loadtxt(io.TextIOWrapper(f), dtype=np.float32)

        X_train = read_zip('UCI HAR Dataset/train/X_train.txt')
        y_train = read_zip('UCI HAR Dataset/train/y_train.txt').astype(np.int64) - 1
        X_test  = read_zip('UCI HAR Dataset/test/X_test.txt')
        y_test  = read_zip('UCI HAR Dataset/test/y_test.txt').astype(np.int64) - 1

    out.mkdir(parents=True, exist_ok=True)
    np.save(out / 'X_train.npy', X_train)
    np.save(out / 'y_train.npy', y_train)
    np.save(out / 'X_test.npy',  X_test)
    np.save(out / 'y_test.npy',  y_test)

    print(f"[UCI HAR] Done.")
    print(f"  X_train: {X_train.shape}  y_train: {y_train.shape}")
    print(f"  X_test:  {X_test.shape}   y_test:  {y_test.shape}")
    print(f"  Saved to {out}/")

UCI_ISOLET_TRAIN_URL = (
    'https://archive.ics.uci.edu/ml/machine-learning-databases/'
    'isolet/isolet1+2+3+4.data.Z'
)
UCI_ISOLET_TEST_URL = (
    'https://archive.ics.uci.edu/ml/machine-learning-databases/'
    'isolet/isolet5.data.Z'
)

def _parse_isolet_text(text: str):
    """
    Parse ISOLET .data format: each row has 617 comma-separated floats
    followed by the class label (integer, 1-26).
    Returns X (N, 617) float32, y (N,) int64 (0-based).
    """
    rows_X, rows_y = [], []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(',')]
        if len(parts) != 618:
            continue
        rows_X.append([float(p) for p in parts[:617]])
        rows_y.append(int(round(float(parts[617]))) - 1)  
    X = np.array(rows_X, dtype=np.float32)
    y = np.array(rows_y, dtype=np.int64)
    return X, y

def _decompress_Z(path: str) -> bytes:
    """
    Decompress a UNIX .Z file using unlzw3 (pip install unlzw3).
    Raises ImportError with instructions if not available.
    """
    try:
        from unlzw3 import unlzw
    except ImportError:
        raise ImportError(
            "Package 'unlzw3' is required to decompress ISOLET .Z files.\n"
            "Install it with:  pip install unlzw3\n"
            "Or manually decompress the .Z files and place:\n"
            "  isolet_train.data  and  isolet_test.data\n"
            "in the data/uci_isolet/ directory, then re-run with --manual."
        )
    with open(path, 'rb') as f:
        compressed = f.read()
    return unlzw(compressed)

def prepare_uci_isolet(data_dir: Path, force: bool = False, manual: bool = False):
    out = data_dir / 'uci_isolet'
    if not force and (out / 'X_train.npy').exists():
        print(f"[UCI ISOLET] Already prepared at {out}. Use --force to re-download.")
        return

    out.mkdir(parents=True, exist_ok=True)

    if manual:

        train_file = out / 'isolet_train.data'
        test_file  = out / 'isolet_test.data'
        if not train_file.exists() or not test_file.exists():
            raise FileNotFoundError(
                f"Manual mode: place decompressed ISOLET files as:\n"
                f"  {train_file}\n  {test_file}"
            )
        X_train, y_train = _parse_isolet_text(train_file.read_text())
        X_test,  y_test  = _parse_isolet_text(test_file.read_text())
    else:
        import urllib.request, tempfile

        print("[UCI ISOLET] Downloading train file...")
        train_z, _ = urllib.request.urlretrieve(UCI_ISOLET_TRAIN_URL)
        print("[UCI ISOLET] Downloading test file...")
        test_z,  _ = urllib.request.urlretrieve(UCI_ISOLET_TEST_URL)

        print("[UCI ISOLET] Decompressing (requires unlzw3)...")
        train_bytes = _decompress_Z(train_z)
        test_bytes  = _decompress_Z(test_z)

        X_train, y_train = _parse_isolet_text(train_bytes.decode('ascii', errors='ignore'))
        X_test,  y_test  = _parse_isolet_text(test_bytes.decode('ascii', errors='ignore'))

    np.save(out / 'X_train.npy', X_train)
    np.save(out / 'y_train.npy', y_train)
    np.save(out / 'X_test.npy',  X_test)
    np.save(out / 'y_test.npy',  y_test)

    print(f"[UCI ISOLET] Done.")
    print(f"  X_train: {X_train.shape}  y_train: {y_train.shape}")
    print(f"  X_test:  {X_test.shape}   y_test:  {y_test.shape}")
    print(f"  Saved to {out}/")

UCI_SPAMBASE_URL = (
    'https://archive.ics.uci.edu/ml/machine-learning-databases/'
    'spambase/spambase.data'
)

def prepare_spambase(data_dir: Path, force: bool = False, test_fraction: float = 0.2):
    out = data_dir / 'spambase'
    if not force and (out / 'X_train.npy').exists():
        print(f"[Spambase] Already prepared at {out}. Use --force to re-download.")
        return

    print("[Spambase] Downloading...")
    path, _ = urllib.request.urlretrieve(UCI_SPAMBASE_URL)

    data = np.loadtxt(path, delimiter=',', dtype=np.float32)  
    X = data[:, :57].astype(np.float32)
    y = data[:, 57].astype(np.int64)  

    rng = np.random.RandomState(42)
    idx = rng.permutation(len(X))
    n_test  = int(len(X) * test_fraction)
    n_train = len(X) - n_test
    train_idx, test_idx = idx[:n_train], idx[n_train:]

    out.mkdir(parents=True, exist_ok=True)
    np.save(out / 'X_train.npy', X[train_idx])
    np.save(out / 'y_train.npy', y[train_idx])
    np.save(out / 'X_test.npy',  X[test_idx])
    np.save(out / 'y_test.npy',  y[test_idx])

    print(f"[Spambase] Done.")
    print(f"  X_train: {X[train_idx].shape}  y_train: {y[train_idx].shape}")
    print(f"  X_test:  {X[test_idx].shape}   y_test:  {y[test_idx].shape}")
    print(f"  Class balance — train: {np.bincount(y[train_idx])}, "
          f"test: {np.bincount(y[test_idx])}")
    print(f"  Saved to {out}/")

def main():
    parser = argparse.ArgumentParser(description='Prepare UCI vector datasets')
    parser.add_argument('--dataset', choices=['uci_har', 'uci_isolet', 'spambase', 'all'],
                        default='all')
    parser.add_argument('--data_dir', default='./data',
                        help='Root data directory (default: ./data)')
    parser.add_argument('--force', action='store_true',
                        help='Re-download even if files already exist')
    parser.add_argument('--manual', action='store_true',
                        help='ISOLET: read from manually decompressed .data files')
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    if args.dataset in ('uci_har', 'all'):
        prepare_uci_har(data_dir, force=args.force)

    if args.dataset in ('uci_isolet', 'all'):
        prepare_uci_isolet(data_dir, force=args.force, manual=args.manual)

    if args.dataset in ('spambase', 'all'):
        prepare_spambase(data_dir, force=args.force)

if __name__ == '__main__':
    main()
