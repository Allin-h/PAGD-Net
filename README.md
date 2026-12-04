# PAGD-Net

**Progressive Alignment with Gated Feature Fusion and Difficulty-Aware Decision Fusion**

PAGD-Net is a framework for cross-subject emotion recognition from EEG and eye-movement features. It combines progressive feature alignment across subjects, gated fusion of the two modalities, and decision fusion over the EEG, eye-movement, and fused-feature classifiers.

## Installation

Create a virtual environment and run these commands from the repository root. Use a PyTorch build that matches your CPU or CUDA setup.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch numpy scipy scikit-learn
```

On Linux or macOS, activate the environment with `source .venv/bin/activate`.

## Data

Request SEED, SEED-IV, and SEED-V from the [official SEED dataset site](https://bcmi.sjtu.edu.cn/home/seed/downloads.html). Set `EEG_DATA_ROOT` to the directory containing the prepared EEG and eye-movement feature files.

```powershell
$env:EEG_DATA_ROOT = 'D:/EegDatasets'
```

On Linux or macOS, use `export EEG_DATA_ROOT=/path/to/EegDatasets`.

| Dataset argument | EEG files relative to `EEG_DATA_ROOT` | Eye-movement files relative to `EEG_DATA_ROOT` |
| --- | --- | --- |
| `seed` | `SEED/eeg_used_4s/{subject}_{session}.npz` | `SEED/eye_tracking_feature/{subject}_{session}` |
| `seed_iv` | `SEED_IV/eeg_feature_smooth/{session}/{subject}.mat` | `SEED_IV/eye_feature_smooth/{session}/{subject}.mat` |
| `seed_v` | `SEED_V/EEG_DE_features/{subject}_123.npz` | `SEED_V/Eye_movement_features/{subject}_123.npz` |

`{subject}` and `{session}` are numeric IDs. The SEED layout uses prepacked features. The EEG archive contains `train_data`, `test_data`, `train_label`, and `test_label`. Its eye-movement file is an extensionless pickle with `train_data_eye` and `test_data_eye`. SEED-IV uses `de_LDS1` through `de_LDS24` for EEG and `eye_1` through `eye_24` for eye movement. The SEED-V EEG archive contains `data` and `label`, and the eye-movement archive contains `data`. Use trusted files because the shared [data loader](utils/datasets.py) deserializes pickled features.

## Training and evaluation

The scripts run leave-one-subject-out (LOSO) folds within each session. There are three sessions per dataset, with 12 eligible subjects for SEED, 15 for SEED-IV, and 16 for SEED-V. The SEED runs exclude subjects 6, 7, and 15. The main implementation is in [network.py](network.py) and [models/](models/), with [train.py](train.py) as its entry point.

To check the main training workflow on one held-out subject in the first session of SEED, run:

```bash
python train.py --datasets seed --sessions 1 --subject-limit 1 --epochs 1 --device cpu --results-dir ./outputs/smoke
```

To run all eligible folds across the three datasets, run:

```bash
python train.py --datasets all --sessions all --train-target overall --device auto --results-dir ./outputs/pagd-net
```

The main entry point writes checkpoints under `overall/param/` and per-fold accuracy, macro-F1, and AUC under `overall/metrics/`, relative to `--results-dir`. It accepts `--skip` to reuse saved checkpoints.

## Comparison methods

| Method | Script |
| --- | --- |
| CiABL | [comparisons/ciabl.py](comparisons/ciabl.py) |
| DISD-Net | [comparisons/disd_net.py](comparisons/disd_net.py) |
| MMDA | [comparisons/mmda.py](comparisons/mmda.py) |
| CSMM | [comparisons/csmm.py](comparisons/csmm.py) |
| CFDA-CSF | [comparisons/cfda_csf.py](comparisons/cfda_csf.py) |

Use `--dataset`, `--session`, and `--val-subject` to select a single fold. Use `--run-all` for all datasets, sessions, and eligible subjects. Give each method its own `--output` directory.

```bash
python comparisons/cfda_csf.py --dataset seed --session 1 --val-subject 1 --epochs 1 --output ./outputs/smoke-cfda-csf
python comparisons/cfda_csf.py --run-all --output ./outputs/cfda-csf
```

Each comparison script writes per-fold CSV results, a dataset-level CSV summary, and per-dataset spreadsheets to its output directory. Use `--help` on the relevant script for method-specific options.
