# MetaKV

Trains three LightGBM models (latency, peak memory, and P(correct), each predicting a
length-10 vector over 10 KV-cache compression configs) from offline per-prompt profiling
data, then uses them to drive MetaKV's adaptive per-prompt compression selection and
compares it against an Oracle (perfect-model) upper bound and a Static Baseline.
All data in and results out go through **Google Drive**

## Folder structure

```
MetaKV/
├── evaluate_metakv.ipynb              # main evaluation notebook (run last)
├── metakv_train_lightgbms/
│   ├── 01_total_latency_lightgbm_kfold.ipynb
│   ├── 02_peak_memory_lightgbm_kfold.ipynb
│   └── 03_correct_prob_lightgbm_kfold.ipynb
├── metakv_offline_profiling/          # local copy of the input CSVs -- upload to Drive
└── metakv_lightgbms/                  # local copy of trained models (Colab writes to Drive, not here)
```

## Prerequisites

- A Google account with Google Drive.
- [Google Colab](https://colab.research.google.com) — every notebook is written for Colab
  (`google.colab.drive.mount`) and installs its own Python dependencies via `pip` on
  first run.

## One-time setup

Upload the contents of `metakv_offline_profiling/` to your Google Drive at:

```
MyDrive/metakv_offline_profiling/
```

This needs one `*_per_prompt.csv` file per (compression config × dataset) — 10 configs ×
4 datasets = 40 files. The one exception is `hellaswag`, which ships as
`..._hellaswag_batch1_per_prompt.csv` + `..._hellaswag_batch2_per_prompt.csv` instead of
a single combined file — the notebooks handle that split automatically.

That's the only manual step. `MyDrive/metakv_lightgbms/` and `MyDrive/metakv_results/`
are created automatically by the notebooks the first time they run.

## Run order

Training the three LightGBM models is the slow part (see below), so if you already have
a trained set of `.joblib` files — for instance the ones already sitting in the local
`metakv_lightgbms/` folder in this repo — you don't need to rerun the training notebooks
at all. Just upload that folder to `MyDrive/metakv_lightgbms/` on Drive as well, and skip
straight to step 2.

**1. Train the three LightGBM models** — open each notebook in
`metakv_train_lightgbms/` in Colab and run all cells (order among these three doesn't
matter, they're independent):

- `01_total_latency_lightgbm_kfold.ipynb`
- `02_peak_memory_lightgbm_kfold.ipynb`
- `03_correct_prob_lightgbm_kfold.ipynb`

Each mounts Drive (approve the OAuth prompt), reads `MyDrive/metakv_offline_profiling/`,
runs a repeated stratified k-fold hyperparameter search, and saves its model to
`MyDrive/metakv_lightgbms/`. **This is slow** — each notebook fits on the order of
~14,000 LightGBM models during the grid search, so budget real time (or a stronger Colab
runtime) rather than expecting a quick run.

**2. Run the evaluation** — open `evaluate_metakv.ipynb` in Colab and run all cells. It
loads the three trained models from `MyDrive/metakv_lightgbms/`, reproduces the same
train/test split used during training, runs MetaKV's adaptive selection loop plus the
Oracle and Static Baseline comparisons across all 16 latency×memory constraint
combinations, and writes every table and chart to `MyDrive/metakv_results/`.

Do not run this before all three training notebooks have finished — it will fail with a
clear `FileNotFoundError` naming the missing `.joblib` file if any model isn't there yet.

## Outputs

**`MyDrive/metakv_lightgbms/`** — the three trained models:
- `reg_total_latency_lightgbm.joblib`
- `reg_peak_memory_lightgbm.joblib`
- `clf_correct_lightgbm.joblib`

**`MyDrive/metakv_results/`** — every table (CSV) and chart (PNG) `evaluate_metakv.ipynb`
produces, including the CSR/accuracy/violation comparisons between MetaKV, the Oracle,
and the Static Baseline, MetaKV's compression-method selection proportions, and the
MetaKV-vs-Static-Baseline CSR heatmap.

You only need to open Google Drive once at the end to look at the results in
`metakv_results/` — nothing in between requires checking it.
