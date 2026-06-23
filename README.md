# Robust Score-Based Generative Modelling with Tsallis–Gaussian Perturbations

Companion code for the paper.

## Setup

```bash
pip install torch torchvision numpy scipy scikit-learn pyyaml tqdm
```

## Data preparation

### Images (CelebA)
```bash
python prepare_celeba.py --data_dir ./data
```

### Tabular — classification (Spambase / UCI HAR / UCI ISOLET)
```bash
python prepare_uci_data.py --dataset spambase   --data_dir ./data
python prepare_uci_data.py --dataset uci_har    --data_dir ./data
python prepare_uci_data.py --dataset uci_isolet --data_dir ./data
```

### Tabular — regression (Superconductivity / BlogFeedback / Communities & Crime)
```bash
python prepare_regression_data.py --dataset superconduct       --data_dir ./data
python prepare_regression_data.py --dataset blog_feedback      --data_dir ./data
python prepare_regression_data.py --dataset communities_crime  --data_dir ./data
```

### Financial (FF48 / FF100)
```bash
python prepare_ff48.py  --data_dir ./data
python prepare_ff100.py --data_dir ./data
python prepare_mktidx.py --source ff48  --data_dir ./data
python prepare_mktidx.py --source ff100 --data_dir ./data
```

## Training

### Images
```bash
python src/train.py --config configs/celeba_tsmld.yaml
```

### Tabular (classification / regression)
```bash
python src/train_vector.py --config configs/spambase_tsmld.yaml
python src/train_vector.py --config configs/superconduct_tsmld.yaml
```

### Financial
```bash
python src/train_vector.py --config configs/ff48_tsmld.yaml
python src/train_vector.py --config configs/ff100_tsmld.yaml
```

Sampling hyperparameters for FF48 and FF100 (step sizes, per-class residual
sigma schedules) are fixed constants in `src/train_vector.py`
(`_FINANCIAL_SAMPLING`) and do not need to be set in the config file.

## Evaluation

### Financial — stylized facts
```bash
python evaluate_ff48.py  --ckpt training_runs/<run>/checkpoints/ckpt_final.pt
python evaluate_ff100.py --ckpt training_runs/<run>/checkpoints/ckpt_final.pt
```

### Financial — univariate market-index benchmark
```bash
# Prepare equal-weighted market-index windows
python prepare_mktidx.py --source ff48  --data_dir ./data
python prepare_mktidx.py --source ff100 --data_dir ./data

# SMLD / TSMLD from checkpoint
python gen_mktidx_from_ff48_ckpt.py  --ckpt training_runs/<run>/checkpoints/ckpt_final.pt --n_gen 2000
python gen_mktidx_from_ff100_ckpt.py --ckpt training_runs/<run>/checkpoints/ckpt_final.pt --n_gen 2000

# GAN baselines (bootstrap / QuantGANs / Fin-GAN)
python baselines/mktidx/run_baselines.py --method bootstrap --source ff48
python baselines/mktidx/run_baselines.py --method quantgans --source ff48
python baselines/mktidx/run_baselines.py --method finggan   --source ff48
```

## Ablation configs

| Config | Description |
|---|---|
| `ff48_tsmld_q1.5_noweight.yaml` | Tsallis kernel q=1.5, IS weight disabled |
| `ff48_tsmld_q1.35_noweight.yaml` | Tsallis kernel q=1.35, IS weight disabled |
| `ff48_smld_weighted.yaml` | Gaussian kernel, Tsallis IS weight q=1.5 |
| (ff100 equivalents) | Same structure for FF100 |

## Config reference

Key fields shared across all configs:

```yaml
noise:
  algorithm: TSMLD    # SMLD or TSMLD
  q0: 1.35           # Tsallis index (1.0 = Gaussian)
  sigma_min: 0.01
  sigma_max: 3.0
  num_levels: 25

training:
  num_steps: 10000
  batch_size: 2048
  learning_rate: 1.0e-4
  lambda_q: 0.05           # auxiliary q-log-score weight
  disable_tsallis_weight: false   # set true to ablate IS weighting
```
