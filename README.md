# 📈 Volatility Curve Prediction

Machine learning pipeline for **predicting missing implied volatility (IV) values across an options volatility surface**, developed for the Kaggle **Volatility Smile Prediction** competition.

The project evaluates multiple iterative-imputation strategies using different machine-learning estimators and selects a tuned **ExtraTreesRegressor + IterativeImputer** pipeline based on public leaderboard RMSE.

---

## 📌 Project Overview

Implied volatility is one of the most important quantities in options markets.

For a given underlying asset, implied volatility varies across:

* Strike prices
* Call/Put contracts
* Expiries
* Time

This produces a structured **volatility surface**, often exhibiting patterns such as the **volatility smile** and **volatility skew**.

In this competition, a portion of the implied-volatility values is missing.

### Objective

> **Accurately reconstruct the missing implied-volatility values using the available market features and observed IV values.**

The predictions are evaluated using **Root Mean Squared Error (RMSE)**.

---

# 🎯 Problem Statement

The dataset contains an options volatility grid with:

* Timestamp
* Underlying price
* Call implied volatility across multiple strikes
* Put implied volatility across multiple strikes
* 42 anonymized predictor variables (`X0`–`X41`)
* Missing IV observations

The task is therefore an **imputation/regression problem**, rather than a traditional directional stock-price prediction problem.

```text
Observed Market Information
          +
Observed IV Values
          │
          ▼
   Machine Learning Model
          │
          ▼
Missing IV Values
          │
          ▼
Reconstructed Volatility Surface
```

---

# 🧠 Financial Context

### What is Implied Volatility?

Implied volatility represents the level of volatility implied by an option's market price under an option-pricing framework.

Unlike historical volatility, it is **forward-looking** because it is derived from market prices.

For options with different strike prices, IV can form characteristic shapes:

```text
Implied
Volatility
   │
   │       ╲
   │        ╲___
   │            ╲
   │
   └────────────────── Strike
```

Depending on market conditions, the surface can exhibit:

* Volatility smile
* Volatility skew
* Term-structure effects
* Cross-strike dependencies

These structural relationships make the problem suitable for machine-learning-based reconstruction.

---

# 🔬 Data

The competition dataset contains:

| Feature Type | Description                            |
| ------------ | -------------------------------------- |
| `timestamp`  | Observation timestamp                  |
| `underlying` | Underlying asset price                 |
| `X0`–`X41`   | Anonymized predictor variables         |
| `call_iv_*`  | Call implied volatility across strikes |
| `put_iv_*`   | Put implied volatility across strikes  |

Some IV values are masked/missing and need to be reconstructed.

---

# 🏗️ End-to-End Workflow

```text
              Kaggle Dataset
                    │
                    ▼
             Data Loading
                    │
                    ▼
          Data Type Optimization
                float32
                    │
                    ▼
       Identify IV + Predictor Columns
                    │
                    ▼
       ┌────────────────────────────┐
       │  Missing IV Reconstruction  │
       └─────────────┬──────────────┘
                     │
                     ▼
             Iterative Imputation
                     │
          ┌──────────┼──────────┐
          │          │          │
          ▼          ▼          ▼
      Bayesian    Random      Extra
       Ridge      Forest      Trees
          │          │          │
          └──────────┼──────────┘
                     │
                     ▼
              Model Comparison
                     │
                     ▼
             Hyperparameter Tuning
                     │
                     ▼
             Best Configuration
                     │
                     ▼
          Reconstruct Missing IVs
                     │
                     ▼
              submission.csv
```

---

# ⚙️ Methodology

## 1. Data Loading

The competition data is loaded from Parquet files:

```text
train_data.parquet
test_data.parquet
sample_submission.csv
```

The data is converted to `float32` where appropriate to improve memory efficiency.

---

## 2. Feature Selection

The modeling pipeline uses:

```text
X0 – X41
underlying
+
IV columns
```

The IV columns containing missing values are included in the iterative imputation process.

---

## 3. Iterative Imputation

The central technique used in this project is:

**`sklearn.experimental.IterativeImputer`**

Instead of replacing missing values independently, IterativeImputer models each incomplete feature as a function of the other available features.

Conceptually:

```text
Missing IV₁
    ↑
Predicted using other available features

Missing IV₂
    ↑
Predicted using updated feature information

Missing IV₃
    ↑
Predicted using updated feature information

        ...
```

The process is repeated for multiple iterations until the imputation process reaches the configured stopping condition.

---

# 🌳 Why ExtraTrees?

Multiple estimators were tested inside the iterative-imputation framework.

The final model uses:

**ExtraTreesRegressor**

ExtraTrees is well suited to this problem because it can capture:

* Non-linear relationships
* Feature interactions
* Complex dependencies between IV values
* Relationships between anonymized market variables and IV

It also avoids requiring a strong parametric assumption about the relationship between predictors and implied volatility.

---

# 🧪 Model Experimentation

The `all_imputers.ipynb` notebook contains experiments with approximately **25 IterativeImputer configurations** using different estimators.

The models explored include:

| Estimator               | Best Public RMSE |
| ----------------------- | ---------------: |
| **ExtraTreesRegressor** | **~0.000000624** |
| RandomForestRegressor   |     ~0.000000676 |
| XGBoost (GPU)           |     ~0.000001977 |
| LightGBM (GPU)          |     ~0.000000964 |
| BayesianRidge           |     ~0.000005550 |

The results show that tree-based ensemble methods performed particularly well for this reconstruction task, with the tuned ExtraTrees configuration producing the strongest public leaderboard result among the tested approaches.

---

# 🏆 Final Model

The selected configuration uses:

```python
ExtraTreesRegressor(
    n_estimators=800,
    max_depth=35,
    max_features=0.2,
    bootstrap=False,
    min_samples_leaf=2,
    random_state=0,
    n_jobs=-1
)
```

inside:

```python
IterativeImputer(
    estimator=reg_et,
    max_iter=25,
    tol=0,
    skip_complete=True,
    imputation_order="roman",
    random_state=0
)
```

These settings produced the best public leaderboard result in the experiments documented in the repository.

---

# 📊 Results

### Best Public Leaderboard RMSE

**≈ 6.24 × 10⁻⁷**

This was the best result among the configurations tested in the project.

### Model Ranking

```text
ExtraTrees       ████████████████████  Best
RandomForest     ██████████████████
LightGBM         █████████████
XGBoost          █████████
BayesianRidge    ███
```

Lower RMSE is better.

---

# 🔄 Final Prediction Pipeline

The final pipeline can be summarized as:

```text
Train + Test Data
       │
       ▼
Identify Predictor + IV Columns
       │
       ▼
IterativeImputer
       │
       ▼
ExtraTreesRegressor
       │
       ▼
Iteratively Reconstruct Missing IVs
       │
       ▼
Remove Predictor Columns
       │
       ▼
Keep timestamp + IV predictions
       │
       ▼
submission.csv
```

---

# 📁 Repository Structure

```text
Volatility-Curve-Prediction/
│
├── README.md
│
├── all_imputers.ipynb
│   └── Experiments across multiple
│       IterativeImputer configurations
│
├── best_submission.ipynb
│   └── Final optimized pipeline
│
└── submission.csv
    └── Final imputed predictions
```

The repository currently contains these core artifacts.

---

# 🛠️ Tech Stack

| Category          | Technology                                       |
| ----------------- | ------------------------------------------------ |
| Language          | Python                                           |
| Data Processing   | Pandas, NumPy                                    |
| Machine Learning  | Scikit-learn                                     |
| Primary Model     | ExtraTreesRegressor                              |
| Imputation        | IterativeImputer                                 |
| Additional Models | Random Forest, XGBoost, LightGBM, Bayesian Ridge |
| Environment       | Kaggle Notebook                                  |
| Dataset Format    | Parquet                                          |
| Evaluation Metric | RMSE                                             |
| Version Control   | Git / GitHub                                     |

The repository documents XGBoost and LightGBM as optional dependencies for the GPU-based experiments.

---

# 🚀 Reproducibility

## 1. Clone the Repository

```bash
git clone https://github.com/vashurathour/Volatility-Curve-Prediction.git
```

```bash
cd Volatility-Curve-Prediction
```

## 2. Install Dependencies

```bash
pip install pandas numpy scikit-learn
```

For the optional GPU experiments:

```bash
pip install xgboost lightgbm
```

---

## 3. Download Competition Data

Download the competition dataset from Kaggle and place:

```text
train_data.parquet
test_data.parquet
sample_submission.csv
```

inside the appropriate Kaggle input directory.

The current notebooks use:

```text
/kaggle/input/volatility-smile-prediction/
```

as the default data location.

---

## 4. Run the Final Pipeline

Open:

```text
best_submission.ipynb
```

and execute the notebook from top to bottom.

The resulting prediction file is:

```text
submission.csv
```

---

# 🔍 Experiment Tracking

The project separates experimentation from the final submission pipeline.

### `all_imputers.ipynb`

Used for:

* Testing different estimators
* Comparing imputation strategies
* Recording public leaderboard RMSE
* Hyperparameter exploration

### `best_submission.ipynb`

Used for:

* Final model configuration
* Final imputation pipeline
* Generating submission predictions

This separation keeps the experimental process and final reproducible pipeline easier to understand.

---

# ⚠️ Important Evaluation Note

The RMSE values recorded in `all_imputers.ipynb` are **public leaderboard scores**, rather than independently computed validation metrics inside the repository.

Therefore, the reported performance should be interpreted as:

> **Public leaderboard performance for the Kaggle competition**, not as a fully independent out-of-sample research backtest.

This distinction is important when evaluating machine-learning models for financial applications.

---

# ⚠️ Limitations

### 1. Public Leaderboard Dependence

The headline score is based on the competition's public leaderboard.

### 2. Limited Financial Interpretability

The competition includes anonymized features (`X0`–`X41`), which limits economic interpretation of individual predictors.

### 3. Imputation vs Forecasting

This project reconstructs **missing IV observations**. It should not be interpreted as a direct forecast of future market volatility.

### 4. No Trading Strategy

The model optimizes IV reconstruction accuracy and does not directly establish a profitable options trading strategy.

### 5. No Guaranteed Arbitrage-Free Surface

A low RMSE does not automatically guarantee that the reconstructed IV surface satisfies every financial no-arbitrage constraint.

---

# 📈 Future Improvements

Potential extensions include:

### Financial Structure

* Add moneyness features
* Add time-to-expiry features
* Model IV smile/skew explicitly
* Incorporate volatility-surface parameterizations
* Add no-arbitrage constraints

### Machine Learning

* Hyperparameter optimization
* Ensemble multiple imputation models
* Neural-network-based surface reconstruction
* Transformer-based time-series modeling
* Specialized tabular models

### Validation

* Cross-validation designed for financial time series
* Holdout evaluation
* Per-strike error analysis
* Per-expiry error analysis
* Error analysis across market regimes

### Explainability

* Feature importance
* SHAP analysis
* Partial dependence
* Prediction-error diagnostics

---

# 💡 Key Learnings

This project provided practical experience with:

* Options and implied volatility
* Volatility smile / surface structure
* Missing-data reconstruction
* Iterative imputation
* Tree-based ensemble models
* Hyperparameter tuning
* Model comparison
* RMSE-based evaluation
* Kaggle experimentation
* Memory-efficient data processing
* Reproducible ML workflows

More importantly, it demonstrates how **domain structure and machine learning can be combined for quantitative-finance problems**.

---

# 🎯 Business / Quantitative Relevance

Accurate volatility information is important in:

* Options pricing
* Risk management
* Volatility trading
* Hedging
* Derivatives analytics
* Portfolio risk
* Quantitative research

The project focuses on one component of this broader workflow:

```text
Options Market Data
       ↓
Implied Volatility Surface
       ↓
Missing IV Reconstruction
       ↓
Improved Volatility Dataset
       ↓
Downstream Options Analytics
```

---

# 👨‍💻 Author

**Vashu Rathour**

B.Tech CSE (Data Science)

Areas of interest:

* Machine Learning
* Quantitative Finance
* Options & Derivatives
* Data Science
* AI/ML
* Statistical Modeling

**GitHub:**
https://github.com/vashurathour

---

## ⭐ Project

If you find the project useful, consider giving the repository a ⭐.
