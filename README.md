# Volatility Curve Prediction

Predicting missing values in an options **implied volatility (IV) surface** — call/put IV across a range of strike prices over time — using scikit-learn's `IterativeImputer` with tree-based and linear estimators.

This was built for the Kaggle competition **["Volatility Smile Prediction"](https://www.kaggle.com/competitions/volatility-smile-prediction)**.

## Overview

The dataset contains an options volatility grid: for each `timestamp`, implied volatilities for calls and puts (`call_iv_*`, `put_iv_*`) across multiple strike prices, plus 42 anonymized predictor columns (`X0`–`X41`) and an `underlying` price column. Some IV values are missing, and the task is to **impute them as accurately as possible** (scored by RMSE).

The repo contains two notebooks:

| File | Purpose |
|---|---|
| [`all_imputers.ipynb`](./all_imputers.ipynb) | Experiment log of ~25 different `IterativeImputer` configurations, each paired with a different base estimator (BayesianRidge, RandomForest, ExtraTrees, XGBoost-GPU, LightGBM-GPU), with the public leaderboard RMSE recorded for each |
| [`best_submission.ipynb`](./best_submission.ipynb) | Clean, final pipeline using the best-performing configuration (tuned `ExtraTreesRegressor`) to generate `submission.csv` |
| `submission.csv` | Final imputed output, ready for submission |

## Approach

1. Load `train_data.parquet` / `test_data.parquet` (Kaggle competition data) and cast to `float32` for memory efficiency.
2. Select predictor columns (`X0`–`X41`, `underlying`) and concatenate with the IV columns that contain missing values.
3. Fit an `IterativeImputer` — which models each column with missing values as a function of the others and iterates to convergence — using a tuned `ExtraTreesRegressor` as the internal estimator.
4. Drop the predictor columns from the imputed output, keep `timestamp` + the imputed IV columns, and write `submission.csv`.

### Best configuration

```python
ExtraTreesRegressor(
    n_estimators=800,
    max_depth=35,
    max_features=0.2,
    bootstrap=False,
    min_samples_leaf=2,
    random_state=0,
    n_jobs=-1,
)

IterativeImputer(
    estimator=reg_et,
    max_iter=25,
    tol=0,
    skip_complete=True,
    imputation_order='roman',
    random_state=0,
)
```

This configuration scored **~6.24e-7 RMSE** on the public leaderboard, the best of all configurations tried.

### Estimators compared (see `all_imputers.ipynb`)

| Estimator | Best public RMSE in this notebook |
|---|---|
| ExtraTreesRegressor | **0.000000624** ← best |
| RandomForestRegressor | 0.000000676 |
| LightGBM (GPU) | 0.000000964 |
| BayesianRidge | 0.000005550 |
| XGBoost (GPU) | 0.000001977 |

Tree-based ensembles (ExtraTrees, RandomForest) consistently outperformed linear and gradient-boosted approaches for this imputation task, with ExtraTrees edging out RandomForest after extensive hyperparameter tuning (tree count, depth, feature sampling, bootstrap, iteration count/tolerance).

## Requirements

```
pandas
numpy
scikit-learn
xgboost      # optional, only needed for the GPU XGBoost experiments
lightgbm     # optional, only needed for the GPU LightGBM experiments
```

## Usage

1. Download the competition data from Kaggle and place `train_data.parquet`, `test_data.parquet`, and `sample_submission.csv` under `/kaggle/input/volatility-smile-prediction/` (or update the paths in the notebook).
2. Run `best_submission.ipynb` top to bottom.
3. `submission.csv` will be generated in the working directory.

To explore alternative imputers and their scores, see `all_imputers.ipynb`.

## Notes

- All experiments were run within Kaggle's notebook environment (hence the `/kaggle/input/...` paths and GPU-enabled estimators).
- RMSE values in `all_imputers.ipynb` are public-leaderboard scores recorded directly as comments next to each configuration, not computed in this repo.
