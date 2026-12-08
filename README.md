# GlioFuse

Code for training and evaluating GlioFuse, a deep-learning model that fuses MRI and whole-slide image (WSI) features to predict overall survival in glioma.

The repository contains the data preparation, model definition, cross-validated training, external evaluation and risk-stratification code. It works on pre-extracted feature tables; feature extraction from raw images is not part of this repository. Patient data are not included.

## Models

`scripts/networks.py` defines the models compared in the study:

| Name | Description |
| --- | --- |
| `PathNet` | WSI features only |
| `RadNet` | MRI features only |
| `EarlyFusionNet` | Early (feature-level) fusion |
| `BilinearFusionNet` | Gated bilinear fusion (GlioFuse) |
| `LateFusionNet_A` | Late fusion, average of unimodal risks |
| `LateFusionNet_W` | Late fusion, learned weighting of unimodal risks |

The hyperparameters used for each model are stored in `OPTIMIZED_HYPERPARAMS` in `scripts/config.py`.

## Installation

```bash
git clone https://github.com/xwumed/GlioFuse.git
cd GlioFuse
pip install -r requirements.txt
```

A CUDA-capable GPU is recommended. Pass `--gpu_ids -1` to run on CPU.

## Input data

Place three CSV files per cohort in `data/`, named `<cohort>_mri.csv`, `<cohort>_wsi.csv` and `<cohort>_cli.csv`. Rows are matched across files by `case_id`.

| File | Columns |
| --- | --- |
| `<cohort>_cli.csv` | `case_id`, `os.status` (1 = death, 0 = censored), `os.days` |
| `<cohort>_mri.csv` | `case_id`, then per-sequence features named `<SEQ>_feature_<i>` for `T1WI`, `T1CE`, `T2WI` and `T2FLAIR` |
| `<cohort>_wsi.csv` | `case_id`, then 768 slide-level features named `path_<i>` |

The development and external test cohorts are set by `TRAIN_COHORTS` and `TEST_COHORT` at the bottom of `scripts/prepare_data.py`. Change them to match your own cohort names.

## Usage

Run all commands from the repository root.

### 1. Prepare the data

```bash
python scripts/prepare_data.py
```

This step:

- reduces the MRI features to 768 dimensions (192 per sequence) with per-sequence autoencoders fitted on the development cohorts only;
- harmonises features across cohorts with ComBat;
- writes the 5-fold cross-validation splits to `processed_data/cv_splits/` and the external test set to `processed_data/external_test/`.

### 2. Train and evaluate

```bash
python scripts/run_baselines.py --exp_name my_run
```

By default all six models are trained with 5-fold cross-validation. To train a subset, list the models:

```bash
python scripts/run_baselines.py --exp_name my_run --models_to_run BilinearFusionNet
```

For each model this step:

- trains one model per fold and saves the weights and out-of-fold predictions to `results/checkpoints/my_run/<model>/`;
- evaluates the five fold models on the external test cohort, both individually and as an ensemble (mean of the five predicted risks);
- derives a risk cutoff from the out-of-fold predictions and saves it as `cutoff_info.json`;
- writes a summary of all metrics (C-index, integrated AUC, integrated Brier score, time-dependent AUC) to `results/my_run_complete_report.csv`.

### 3. Risk stratification

```bash
python scripts/apply_cutoff_stratification.py --exp_name my_run --model_name BilinearFusionNet
```

This applies the saved cutoff to the external cohort's ensemble predictions and produces Kaplan–Meier curves with log-rank tests.

To rebuild the cutoff summary table for all models of a run:

```bash
python scripts/generate_cutoff_summary.py --exp_name my_run
```

## Repository layout

| File | Purpose |
| --- | --- |
| `scripts/config.py` | Paths, cohort names, cross-validation settings and hyperparameters |
| `scripts/options.py` | Command-line options |
| `scripts/prepare_data.py` | MRI dimensionality reduction, ComBat harmonisation, CV splits |
| `scripts/data_loaders.py` | Dataset class and per-fold standardisation |
| `scripts/networks.py` | Model architectures |
| `scripts/train_test.py` | Training and evaluation loops |
| `scripts/cv_manager.py` | Cross-validation driver |
| `scripts/run_baselines.py` | Main entry point: training, external evaluation, cutoff derivation |
| `scripts/utils.py` | Cox loss and survival metrics |
| `scripts/logger_manager.py` | Logging |
| `scripts/apply_cutoff_stratification.py` | Risk stratification and Kaplan–Meier analysis |
| `scripts/generate_cutoff_summary.py` | Cutoff summary table |

## Data availability

The patient data used in the study are not distributed with this repository. Please refer to the data availability statement of the paper.
