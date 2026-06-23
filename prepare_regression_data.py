"""
Prepare regression datasets for joint TSMLD experiments.

Joint generation: z = concat(x_raw, y_raw) is stored as X_train.npy (unscaled).
The data_loader fits a QuantileTransformer on the full z at first run and saves it.

Evaluation is done entirely in QT-normalized space:
  x_gen  = X_gen[:, :d]   (generated features, normalized)
  y_gen  = X_gen[:, d]    (generated target, normalized)
  x_test = X_test[:, :d]  (real features, normalized)
  y_test = X_test[:, d]   (real target, normalized)
  Ridge trained on (x_gen, y_gen), tested on (x_test, y_test) → R2/RMSE/MAE.

Saved files (under data/<dataset>/):
  X_train.npy   raw z_train = concat(x, y.reshape(-1,1)), shape (N, d+1)
  X_test.npy    raw z_test,  shape (M, d+1)
  y_train.npy   dummy zeros int64  (for data_loader compatibility)
  y_test.npy    dummy zeros int64

  d (number of x-features) is stored in the YAML as cfg['data']['n_features'].

Usage:
  python prepare_regression_data.py --dataset california_housing --data_dir ./data
  python prepare_regression_data.py --dataset superconduct       --data_dir ./data
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

def prepare_california_housing():
    from sklearn.datasets import fetch_california_housing
    data = fetch_california_housing()
    X = data.data.astype(np.float32)
    y = data.target.astype(np.float32)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"California Housing: {X.shape[1]} features, "
          f"train={len(X_train)}, test={len(X_test)}")
    print(f"  y range: [{y.min():.3f}, {y.max():.3f}]  (median house value x$100k)")
    return X_train, X_test, y_train, y_test

def prepare_superconduct():
    from sklearn.datasets import fetch_openml
    print("Downloading Superconductivity dataset from OpenML...")
    for name, kwargs in [
        ('superconduct',     {'as_frame': False, 'parser': 'auto'}),
        ('Superconductivty', {'as_frame': False, 'parser': 'auto'}),
        ('superconduct',     {'as_frame': False}),
    ]:
        try:
            data = fetch_openml(name=name, **kwargs)
            break
        except Exception as e:
            print(f"  tried name={name!r}: {e}")
    else:
        sys.exit(
            "Could not download Superconductivity dataset.\n"
            "Install a newer scikit-learn: pip install -U scikit-learn\n"
            "Or download manually from: https://archive.ics.uci.edu/dataset/464"
        )

    X = np.array(data.data,   dtype=np.float32)
    y = np.array(data.target, dtype=np.float32)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"Superconductivity: {X.shape[1]} features, "
          f"train={len(X_train)}, test={len(X_test)}")
    print(f"  y range: [{y.min():.3f}, {y.max():.3f}]  (critical temperature K)")
    return X_train, X_test, y_train, y_test

def prepare_wave_energy():
    from sklearn.datasets import fetch_openml
    print("Downloading Wave Energy Converters from OpenML...")
    d = fetch_openml(name='wave_energy', as_frame=False, parser='auto')
    X = d.data.astype(np.float32)
    y = d.target.astype(np.float32)
    print(f"Wave Energy: {X.shape[1]} features, {len(X)} total samples")
    print(f"  y range: [{y.min():.0f}, {y.max():.0f}]  (total farm power, W, continuous)")
    return X, y

def prepare_ct_slices(data_dir: Path = Path('./data')):
    ct_dir = data_dir / 'ct_slices'
    csv_path = ct_dir / 'slice_localization_data.csv'

    if not csv_path.exists():
        import urllib.request, zipfile as _zip
        ct_dir.mkdir(parents=True, exist_ok=True)
        zip_path = ct_dir / 'ct_slices.zip'
        url = 'https://archive.ics.uci.edu/static/public/206/relative+location+of+ct+slices+on+axial+axis.zip'
        print("Downloading CT Slices from UCI...")
        urllib.request.urlretrieve(url, zip_path)
        with _zip.ZipFile(zip_path) as z:
            z.extractall(ct_dir)

    df = pd.read_csv(csv_path)

    X = df.iloc[:, 1:-1].values.astype(np.float32)   
    y = df['reference'].values.astype(np.float32)

    stds = X.std(axis=0)
    zero_frac = (X == 0).mean(axis=0)
    dup_mask = pd.DataFrame(X).T.duplicated().values
    bad_mask = (stds == 0) | (stds < 0.01) | (zero_frac > 0.99) | dup_mask
    X = X[:, ~bad_mask]
    print(f"  Removed {bad_mask.sum()} bad features (constant/near-constant/zero/duplicate)")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"CT Slices: {X.shape[1]} features, train={len(X_train)}, test={len(X_test)}")
    print(f"  y range: [{y.min():.2f}, {y.max():.2f}]  (axial CT position, continuous)")
    return X_train, X_test, y_train, y_test

def prepare_blog_feedback(data_dir: Path = Path('./data')):
    import glob, urllib.request, zipfile as _zip
    blog_dir = data_dir / 'blog_feedback'
    train_csv = blog_dir / 'blogData_train.csv'

    if not train_csv.exists():
        print("BlogFeedback CSV not found, downloading from UCI...")
        blog_dir.mkdir(parents=True, exist_ok=True)
        zip_path = blog_dir / 'blogfeedback.zip'
        url = 'https://archive.ics.uci.edu/static/public/304/blogfeedback.zip'
        urllib.request.urlretrieve(url, zip_path)
        with _zip.ZipFile(zip_path) as z:
            z.extractall(blog_dir)
        print(f"  Extracted to {blog_dir}")

    train_df = pd.read_csv(train_csv, header=None)

    test_files = sorted(glob.glob(str(blog_dir / 'blogData_test-*.csv')))
    test_df = pd.concat([pd.read_csv(f, header=None) for f in test_files], ignore_index=True)

    X_train = train_df.iloc[:, :-1].values.astype(np.float32)
    y_train  = train_df.iloc[:,  -1].values.astype(np.float32)
    X_test  = test_df.iloc[:,  :-1].values.astype(np.float32)
    y_test   = test_df.iloc[:,   -1].values.astype(np.float32)

    tr_mask = y_train > 0
    te_mask = y_test  > 0
    X_train, y_train = X_train[tr_mask], y_train[tr_mask]
    X_test,  y_test  = X_test[te_mask],  y_test[te_mask]

    print(f"BlogFeedback (y>0): {X_train.shape[1]} features, "
          f"train={len(X_train)}, test={len(X_test)}")
    print(f"  y range: [{min(y_train.min(), y_test.min()):.1f}, "
          f"{max(y_train.max(), y_test.max()):.1f}]  (comment count, non-zero only)")
    return X_train, X_test, y_train, y_test

def prepare_communities_crime():
    from ucimlrepo import fetch_ucirepo
    print("Downloading Communities and Crime dataset (UCI ID=183)...")
    d = fetch_ucirepo(id=183)
    X_df = d.data.features.copy()
    y = d.data.targets.values.flatten().astype(np.float32)

    X_df = X_df.replace('?', np.nan)
    for col in X_df.select_dtypes(include='object').columns:
        X_df[col] = pd.to_numeric(X_df[col], errors='coerce')

    thresh = int(0.8 * len(X_df))
    X_df = X_df.dropna(axis=1, thresh=thresh)

    mask = X_df.notna().all(axis=1)
    X_df = X_df[mask]
    y = y[mask.values]

    X = X_df.values.astype(np.float32)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"Communities & Crime: {X.shape[1]} features, "
          f"train={len(X_train)}, test={len(X_test)}")
    print(f"  y range: [{y.min():.4f}, {y.max():.4f}]  (violent crimes per pop, 0-1)")
    return X_train, X_test, y_train, y_test

def save_dataset(dataset: str, X_train, X_test, y_train, y_test, data_dir: Path,
                 max_train_samples: int = None):
    folder = data_dir / dataset
    folder.mkdir(parents=True, exist_ok=True)

    if max_train_samples is not None and max_train_samples < len(X_train):
        ratio = max_train_samples / len(X_train)
        rng = np.random.default_rng(42)
        tr_idx = rng.choice(len(X_train), max_train_samples, replace=False)
        max_test = max(1, round(len(X_test) * ratio))
        te_idx = rng.choice(len(X_test), max_test, replace=False)
        X_train, y_train = X_train[tr_idx], y_train[tr_idx]
        X_test,  y_test  = X_test[te_idx],  y_test[te_idx]
        print(f"  Subsampled: train={len(X_train)}, test={len(X_test)}")

    d = X_train.shape[1]

    z_train = np.concatenate([X_train, y_train.reshape(-1, 1)], axis=1).astype(np.float32)
    z_test  = np.concatenate([X_test,  y_test.reshape(-1, 1)],  axis=1).astype(np.float32)

    np.save(folder / 'X_train.npy', z_train)
    np.save(folder / 'X_test.npy',  z_test)
    np.save(folder / 'y_train.npy', np.zeros(len(z_train), dtype=np.int64))
    np.save(folder / 'y_test.npy',  np.zeros(len(z_test),  dtype=np.int64))

    qt_path = folder / 'qt_transformer.pkl'
    if qt_path.exists():
        qt_path.unlink()
        print("  Removed stale qt_transformer.pkl (will be re-fitted at first training run)")

    print(f"Saved to {folder}/")
    print(f"  z_dim = {d+1}  (d={d} x-features + 1 target as last column)")
    print(f"  X_train.npy : {z_train.shape}  (raw, unscaled)")
    print(f"  X_test.npy  : {z_test.shape}")
    print(f"\nSet in YAML: data.n_features: {d}")
    print(f"Run: python src/train_vector.py --config configs/{dataset}_tsmld.yaml")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=True,
                        choices=['california_housing', 'superconduct',
                                 'wave_energy', 'ct_slices', 'blog_feedback', 'communities_crime'])
    parser.add_argument('--data_dir', default='./data')
    parser.add_argument('--max_train_samples', type=int, default=None,
                        help='Subsample train (and test proportionally). E.g. 20000')
    args = parser.parse_args()

    data_dir = Path(args.data_dir)

    if args.dataset == 'california_housing':
        X_train, X_test, y_train, y_test = prepare_california_housing()
    elif args.dataset == 'superconduct':
        X_train, X_test, y_train, y_test = prepare_superconduct()
    elif args.dataset == 'wave_energy':
        X_all, y_all = prepare_wave_energy()

        rng = np.random.default_rng(42)
        idx = rng.permutation(len(X_all))
        tr_idx, te_idx = idx[:15000], idx[15000:18000]
        X_train, X_test = X_all[tr_idx], X_all[te_idx]
        y_train, y_test = y_all[tr_idx], y_all[te_idx]
    elif args.dataset == 'ct_slices':
        X_train, X_test, y_train, y_test = prepare_ct_slices(data_dir)
    elif args.dataset == 'blog_feedback':
        X_train, X_test, y_train, y_test = prepare_blog_feedback(data_dir)
    else:
        X_train, X_test, y_train, y_test = prepare_communities_crime()

    save_dataset(args.dataset, X_train, X_test, y_train, y_test, data_dir,
                 max_train_samples=args.max_train_samples)
