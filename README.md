# tabular-ml-pipeline

## What this is
A modular, production-style tabular ML pipeline demonstrated on Kaggle's [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk) competition (**private AUC: 0.791**, LightGBM / XGBoost / CatBoost ensemble). The goal was not just to score well but to build something reusable and readable — clean separation between data ingestion, feature engineering, preprocessing, and modeling, with a single config file as the source of truth.

---

## Project Structure

```
├── config.py               # All paths, constants, hyperparameters — edit here only
├── run.py                  # Entry point
├── ensemble.py             # reads OOFs, optimizes weights, writes final submission
├── src/
│   ├── merge.py            # Assembles master feature table from all feature modules
│   ├── model.py            # Stratified k-fold CV, OOF predictions, model factory
│   ├── preprocessor.py     # Custom sklearn-compatible TabularPreprocessor
│   ├── utils.py            # Correlation filtering, aggregation helpers, type conversion
│   └── features/
│       ├── application.py  # Main application table features
│       ├── bureau.py       # Credit bureau aggregations
│       ├── previous_app.py # Previous application aggregations
│       └── cash_balance.py # Cash/credit/installment balance aggregations
├── data/
│   └── raw/                # Place Kaggle CSVs here
└── models/                 # OOF predictions, submission CSVs, feature importances
```

---

## Design Principles

**Standardized interfaces.** Every feature module follows the same contract: takes raw data, returns a DataFrame with one row per `SK_ID_CURR`. Adding a new feature source means adding one function and one line to `_FEATURE_BUILDERS` in `merge.py` — nothing else changes.

**Leak-safe cross-validation.** The `TabularPreprocessor` is fit exclusively on the training fold inside each CV split. Validation and test transforms use the fold's fitted state. No target statistics from held-out data leak into the model.

**Swappable backends.** LightGBM, XGBoost, and CatBoost are supported via a factory pattern in `model.py`. Switch models with a single argument:

```python
train_and_evaluate(train_df, test_df, model_type="lgb")  # or "xgb" or "cat"
```

**General-purpose memory optimization.** convert_types() applies a priority-ordered, rule-based type casting system with user-injectable custom rules — no hardcoded column names or dataset assumptions. Reduces memory footprint significantly on wide DataFrames; uses deep=True for accurate measurement of object and category columns.

**GPU-accelerated correlation filtering.** `correlated_features_torch()` in `utils.py` replaces `pandas.DataFrame.corr()` with a vectorized PyTorch matrix multiplication — 1-2 orders of magnitude faster on CPU alone, with optional GPU acceleration for very wide feature sets.

---

## TabularPreprocessor

A single sklearn-compatible transformer (`BaseEstimator`, `TransformerMixin`) handling all categorical encoding strategies in one class:

| Column type | Strategy |
|---|---|
| Numeric | Median imputation |
| Low-cardinality categorical | Most-frequent imputation + One-Hot Encoding |
| Ordered/hierarchical categorical | Ordinal Encoding |
| High-cardinality categorical | Smoothed Target Encoding |

Categories are extracted from the global training set before CV begins, ensuring consistent OHE shape across folds regardless of which categories appear in a given fold.

---

## Feature Engineering

Built on aggregation utilities in `utils.py`:

- `agg_numeric()` — count / mean / max / min / sum across grouping variable
- `agg_categorical()` — one-hot then sum / mean, with LightGBM-safe column name sanitization
- `agg_two_stage()` — two-level aggregation (loan → client) for hierarchical data sources

Feature modules follow Will Koehrsen's analysis as a baseline, extended with anomaly removal, polynomial interaction terms, and domain-specific ratio features (credit utilization, income ratios, etc.).

---

## Quickstart

**1. Install dependencies**
```bash
pip install -r requirements.txt
```

**2. Download data**

Place the Kaggle competition CSVs in `data/raw/`:
```
application_train.csv
application_test.csv
bureau.csv
bureau_balance.csv
previous_application.csv
POS_CASH_balance.csv
credit_card_balance.csv
installments_payments.csv
```

**3. Run**
```bash
python run.py
```

Outputs written to `models/`:
- `oof_predictions_lgb.csv` — out-of-fold predictions for stacking
- `submission_lgb.csv` — test predictions, ready for Kaggle submission
- `feature_importances_lgb.csv` — mean importance across folds

After running individual models, optimize blend weights across OOF predictions:
```bash
python ensemble.py
```

---

## Results

| Model | CV AUC | Private AUC |
|---|---|---|
| LightGBM | ~0.785 | -
| XGBoost | ~0.785 | — |
| CatBoost | ~0.787 | — |
| Ensemble | ~0.789 | 0.791 |


Ensemble of all three improves marginally over individual models.

---

## Requirements

```
lightgbm
xgboost
catboost
scikit-learn
pandas
numpy
torch
```

## Acknowledgements

Feature engineering follows the analytical approach from [Will Koehrsen's Home Credit notebooks](https://www.kaggle.com/code/willkoehrsen/introduction-to-manual-feature-engineering).
Some aggregation utilities have been refactored for modularity and updated for current pandas API compatibility.
