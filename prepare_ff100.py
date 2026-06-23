"""
Prepare Fama-French 100 Portfolios (10x10 Size × Book-to-Market) daily returns.

Identical pipeline to prepare_ff48.py with the following differences:
  - Source: 100_Portfolios_10x10_daily_CSV.zip (100 portfolios)
  - Output: data/ff100/

Splits (calendar-year boundaries, same as ff48):
  Train:  1990-01-01 -- 2018-12-31
  Test:   2020-01-01 -- 2024-12-31
  (2019 is a gap between train and test)

With market_factor=true: 101 channels (1 market + 100 residuals)
  input_dim = 21 × 101 = 2121

Usage:
  pip install pandas-datareader
  python prepare_ff100.py [--data_dir ./data] [--window 21] [--stride 1]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_FF100_URL = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
    "100_Portfolios_10x10_daily_CSV.zip"
)

def download_ff100() -> pd.DataFrame:
    """Return daily percentage returns DataFrame, index=date, columns=100 portfolios."""
    import io, zipfile, urllib.request

    print(f"  Downloading from French Data Library …")
    try:
        with urllib.request.urlopen(_FF100_URL, timeout=60) as resp:
            data = resp.read()
    except Exception as e:
        sys.exit(f"Download failed: {e}\nURL: {_FF100_URL}")

    zf  = zipfile.ZipFile(io.BytesIO(data))
    csv = zf.read(zf.namelist()[0]).decode('utf-8', errors='replace')
    lines = csv.splitlines()

    header_idx = None
    data_start  = None
    for i, line in enumerate(lines):
        tok = line.split(',')[0].strip()
        if tok.isdigit() and len(tok) == 8:
            header_idx = i - 1
            data_start  = i
            break

    if header_idx is None:
        sys.exit("Could not locate data section in FF100 CSV.")

    block = [lines[header_idx]]
    for line in lines[data_start:]:
        if line.strip() == '':
            break
        block.append(line)

    csv_block = '\n'.join(block)
    df = pd.read_csv(io.StringIO(csv_block), index_col=0, header=0)
    df.index = pd.to_datetime(df.index.astype(str).str.strip(),
                              format='%Y%m%d', errors='coerce')
    df = df[df.index.notna()]
    df.columns = [c.strip() for c in df.columns]
    df = df.apply(pd.to_numeric, errors='coerce')
    print(f"  Parsed: {df.shape[0]} days × {df.shape[1]} portfolios  "
          f"({df.index[0].date()} – {df.index[-1].date()})")
    return df

def preprocess(df_pct: pd.DataFrame,
               train_end: str = '2018-12-31',
               test_start: str = '2020-01-01',
               test_end:   str = '2024-12-31'):
    """Clean, split, z-score normalise — identical to ff48 pipeline."""
    df = df_pct.replace(-99.99, np.nan) / 100.0
    df = df[df.index >= '1990-01-01']
    df = df[df.index <= test_end]

    thresh = int(len(df) * 0.95)
    df = df.dropna(axis=1, thresh=thresh)
    print(f"  Kept {df.shape[1]} portfolios after missing-value filter")

    df = df.ffill().dropna()

    df_train = df[df.index <= train_end]
    df_test  = df[(df.index >= test_start) & (df.index <= test_end)]

    print(f"  Train: {df_train.index[0].date()} – {df_train.index[-1].date()}"
          f"  ({len(df_train)} days)")
    print(f"  Test:  {df_test.index[0].date()}  – {df_test.index[-1].date()}"
          f"  ({len(df_test)} days)")

    mu  = df_train.mean()
    std = df_train.std()
    std[std < 1e-8] = 1e-8

    df_train_z = (df_train - mu) / std
    df_test_z  = (df_test  - mu) / std

    flat = df_train_z.values.flatten()
    print(f"  Train z-score: mean={flat.mean():.4f}  std={flat.std():.4f}"
          f"  range=[{flat.min():.2f}, {flat.max():.2f}]"
          f"  pct outside +-4: {(np.abs(flat)>4).mean()*100:.2f}%")

    return (df_train_z.values.astype(np.float32),
            df_test_z.values.astype(np.float32),
            df_train.values.astype(np.float32),
            df_test.values.astype(np.float32),
            mu.values.astype(np.float32),
            std.values.astype(np.float32),
            list(df.columns))

def make_windows(data: np.ndarray, L: int = 21, stride: int = 1) -> np.ndarray:
    """data: (T, D) -> (N_windows, L*D)"""
    T, D = data.shape
    windows = [data[i:i + L].flatten() for i in range(0, T - L + 1, stride)]
    return np.array(windows, dtype=np.float32)

def compute_regime_labels(W: np.ndarray, L: int, n_channels: int,
                          q_lo: float = 0.20, q_hi: float = 0.80,
                          rv_thresholds: np.ndarray = None
                          ) -> tuple:
    """
    3-class regime label from realized vol of market-factor channel.
      Class 0: low-vol  (RV <= q_lo)
      Class 1: normal   (q_lo < RV < q_hi)
      Class 2: high-vol (RV >= q_hi)

    Market channel positions: 0, n_channels, 2*n_channels, ...

    Returns (labels, rv, thresholds).
    Pass rv_thresholds=(q20, q80) computed on train to label the test set.
    """
    N = len(W)
    mkt_idx = np.arange(0, L * n_channels, n_channels)   
    m = W[:, mkt_idx]                                     
    rv = m.std(axis=1, ddof=1)                            

    if rv_thresholds is None:
        q20 = float(np.quantile(rv, q_lo))
        q80 = float(np.quantile(rv, q_hi))
        rv_thresholds = (q20, q80)
    else:
        q20, q80 = rv_thresholds

    labels = np.ones(N, dtype=np.int64)
    labels[rv <= q20] = 0
    labels[rv >= q80] = 2

    counts = np.bincount(labels, minlength=3)
    print(f"  Regime labels  q20={q20:.4f}  q80={q80:.4f}")
    print(f"    Class 0 (low-vol):  {counts[0]:5d}  ({100*counts[0]/N:.1f}%)")
    print(f"    Class 1 (normal):   {counts[1]:5d}  ({100*counts[1]/N:.1f}%)")
    print(f"    Class 2 (high-vol): {counts[2]:5d}  ({100*counts[2]/N:.1f}%)")
    return labels, rv, rv_thresholds

def market_factor_decomp(R_train_z: np.ndarray, R_test_z: np.ndarray,
                          c_mkt: float = None):
    """One-factor market decomposition — identical to ff48 pipeline."""
    K = R_train_z.shape[1]
    w = np.ones(K, dtype=np.float32) / K

    m_train = R_train_z @ w
    m_test  = R_test_z  @ w

    beta = (m_train[:, None] * R_train_z).sum(axis=0) / ((m_train ** 2).sum() + 1e-12)
    beta = beta / (w @ beta)

    E_train = R_train_z - m_train[:, None] * beta[None, :]
    E_test  = R_test_z  - m_test[:, None]  * beta[None, :]

    cs_mean_train = float(np.abs(E_train @ w).mean())
    print(f"  beta: mean={beta.mean():.4f}  min={beta.min():.4f}  max={beta.max():.4f}")
    print(f"  residual cross-sectional mean (should be ~0): {cs_mean_train:.2e}")

    A_train = np.concatenate([m_train[:, None], E_train], axis=1).astype(np.float32)
    A_test  = np.concatenate([m_test[:, None],  E_test],  axis=1).astype(np.float32)

    A_mu  = A_train.mean(axis=0)
    A_std = A_train.std(axis=0, ddof=1).clip(min=1e-8)
    A_train_n = (A_train - A_mu) / A_std
    A_test_n  = (A_test  - A_mu) / A_std

    if c_mkt is None:
        c_mkt = float(np.sqrt(K))

    print(f"  c_mkt={c_mkt:.3f}  mkt-ch std={A_train_n[:,0].std():.3f}  "
          f"resid-ch std (mean)={A_train_n[:,1:].std():.3f}")

    params = dict(
        beta  = beta.astype(np.float32),
        A_mu  = A_mu.astype(np.float32),
        A_std = A_std.astype(np.float32),
        c_mkt = np.float32(c_mkt),
    )
    return A_train_n.astype(np.float32), A_test_n.astype(np.float32), params

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir',         default='./data')
    parser.add_argument('--window',           type=int,   default=21)
    parser.add_argument('--stride',           type=int,   default=1)
    parser.add_argument('--no_market_factor', action='store_true')
    parser.add_argument('--c_mkt',            type=float, default=None)
    args = parser.parse_args()

    folder = Path(args.data_dir) / 'ff100'
    folder.mkdir(parents=True, exist_ok=True)

    print("Downloading Fama-French 100 Portfolios (10x10) daily returns …")
    df_pct = download_ff100()

    print("Preprocessing …")
    (X_train_z, X_test_z,
     ret_train, ret_test,
     mu, std, asset_names) = preprocess(df_pct)

    use_mf = not args.no_market_factor

    if use_mf:
        print("\nApplying market-factor decomposition …")
        data_train, data_test, mf_params = market_factor_decomp(
            X_train_z, X_test_z, c_mkt=args.c_mkt)
        n_channels = data_train.shape[1]   
    else:
        data_train, data_test = X_train_z, X_test_z
        mf_params = None
        n_channels = X_train_z.shape[1]   

    n_assets = X_train_z.shape[1]   
    L, stride = args.window, args.stride

    print(f"\nBuilding rolling windows  L={L}  stride={stride}  channels={n_channels} …")
    W_train = make_windows(data_train, L, stride)
    W_test  = make_windows(data_test,  L, stride)
    print(f"  Train windows: {W_train.shape}")
    print(f"  Test  windows: {W_test.shape}")

    print("\nComputing regime labels …")
    y_train, _, rv_thresholds = compute_regime_labels(W_train, L, n_channels)
    y_test,  _, _             = compute_regime_labels(W_test,  L, n_channels,
                                                      rv_thresholds=rv_thresholds)
    np.save(folder / 'X_train.npy',           W_train)
    np.save(folder / 'X_test.npy',            W_test)
    np.save(folder / 'y_train.npy',           y_train)
    np.save(folder / 'y_test.npy',            y_test)
    np.save(folder / 'regime_rv_thresholds.npy',
            np.array(rv_thresholds, dtype=np.float32))
    np.save(folder / 'zscore_params.npy',     np.stack([mu, std], axis=1))
    np.save(folder / 'returns_train_raw.npy', ret_train)
    np.save(folder / 'returns_test_raw.npy',  ret_test)
    np.save(folder / 'window_params.npy',
            np.array([L, stride, n_channels], dtype=np.int64))

    with open(folder / 'asset_names.txt', 'w') as f:
        f.write('\n'.join(asset_names))

    for fname in ('mf_beta.npy', 'mf_A_mu.npy', 'mf_A_std.npy', 'mf_c_mkt.npy'):
        p = folder / fname
        if p.exists():
            p.unlink()
    if mf_params is not None:
        np.save(folder / 'mf_beta.npy',  mf_params['beta'])
        np.save(folder / 'mf_A_mu.npy',  mf_params['A_mu'])
        np.save(folder / 'mf_A_std.npy', mf_params['A_std'])
        np.save(folder / 'mf_c_mkt.npy', np.array([mf_params['c_mkt']], dtype=np.float32))
        print(f"  Saved market-factor params (beta, A_mu, A_std, c_mkt)")

    qt_path = folder / 'qt_transformer.pkl'
    if qt_path.exists():
        qt_path.unlink()

    print(f"\nSaved to {folder}/")
    print(f"  input_dim = {L} × {n_channels} = {L * n_channels}"
          + ("  [market-factor decomp]" if use_mf else "  [raw z-score]"))
    print(f"\nRun training:")
    print(f"  python src/train_vector.py --config configs/ff100_smld.yaml")
    print(f"  python src/train_vector.py --config configs/ff100_tsmld.yaml")

if __name__ == '__main__':
    main()
