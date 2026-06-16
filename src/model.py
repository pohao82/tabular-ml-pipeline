"""
src/model.py

Training pipeline (independent of topic).

Design decisions
----------------
- Cross-validation produces OOF (out-of-fold) predictions for stacking
- Test predictions are the mean of fold models (reduces variance).
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from src.preprocessor import TabularPreprocessor

from config import (
    TARGET_COL, ID_COL,
    MODEL_DIR,
    CV_FOLDS,
    RANDOM_SEED,
)

from src.utils import categorize_columns

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def train_and_evaluate(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    model_type: str='xgb',
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Run stratified k-fold cross-validation and generate test predictions.

    Parameters
    ----------
    train_df  : DataFrame with TARGET column.
    test_df   : DataFrame without TARGET column.
    model_type: 'xgb'|'lgb'|'cat'

    Returns
    -------
    oof_df   : DataFrame[SK_ID_CURR, OOF_PRED, TARGET] — for offline evaluation.
    sub_df   : DataFrame[SK_ID_CURR, TARGET] — submission-ready test predictions.
    """
    # prepare matrices: find if missing columns in test, populate with NA, and convert obj to category
    X_train, y_train, X_test = _prepare_matrices(train_df, test_df)

    # Collect all categorical columns
    all_cat_cols = train_df.select_dtypes(include=["category", "object"]).columns.tolist()

    # Extract global categories (ignoring NaNs) to secure structural shape alignment
    categories_blueprint = {
        col: [c for c in train_df[col].unique() if pd.notna(c)]
        for col in all_cat_cols
    }

    # Map based on semantic understanding or simple cardinality thresholds
    if model_type == "lgb":
        # For lightGBM only needs ordinal encoding
        ordinal_columns = all_cat_cols
        ohe_columns = []
        target_columns = []

    else:
        ordinal_keywords = {"RATING", "GRADE", "EDUCATION"}
        encoding_groups = categorize_columns(categories_blueprint,
                                             ohe_threshold=10,
                                             ordinal_keywords=ordinal_keywords)

        ordinal_columns = encoding_groups["ordinal"]
        ohe_columns = encoding_groups["ohe"]
        target_columns = encoding_groups["target"]

    # categorized categorical columns
    logger.info(f"One-Hot columns: {ohe_columns}")
    logger.info(f"Ordinal columns: {ordinal_columns}")
    logger.info(f"Target Encoded columns: {target_columns}")


    model, base_fit_params = initialize_model_and_params(model_type, RANDOM_SEED)

    oof_preds  = np.zeros(len(X_train))
    test_preds = np.zeros(len(X_test))
    fold_aucs  = []

    # instantiate train-valid splitter: safer than kfold (particularly in imblanced data)
    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)

    # The splitter skf returns only indicies
    for i_fold, (trn_idx, val_idx) in enumerate(skf.split(X_train, y_train), 1):
        logger.info("--- Fold %d / %d ---", i_fold, CV_FOLDS)

        X_trn, X_val = X_train.iloc[trn_idx], X_train.iloc[val_idx]
        y_trn, y_val = y_train.iloc[trn_idx], y_train.iloc[val_idx]

        # pipeline
        #  -------
        #pipe = build_pipeline(cat_cols)
        #preprocessor = pipe.named_steps["imputers"]
        #model = pipe.named_steps["lgbm"]

        # --- PRE-TRANSFORMATION / TYPE STANDARDIZATION ---
        if model_type == "cat":

            # CatBoost handles categoricals natively, but panics on pandas 'category' dtypes.
            X_trn_t = prepare_catboost_dataframe(X_trn)
            X_val_t = prepare_catboost_dataframe(X_val)
            X_test_t = prepare_catboost_dataframe(X_test)

            # Identify the categorical feature locations based on the cleaned matrix
            cat_features_idx = [
                X_trn_t.columns.get_loc(c) for c in X_trn_t.columns
                if X_trn_t[c].dtype in ['object', 'string', 'O']
            ]

        else:
            # For xgb and lgb -> custom TabularPreprocessor
            preprocessor = TabularPreprocessor(
                ohe_cols=ohe_columns,
                ord_cols=ordinal_columns,
                tar_cols=target_columns,
                categories_dict=categories_blueprint,
                smoothing=12
            )

            # exclude held-out fold for fit
            preprocessor.fit(X_trn, y_trn)
            X_trn_t = preprocessor.transform(X_trn)
            X_val_t = preprocessor.transform(X_val)
            X_test_t = preprocessor.transform(X_test)

        # Clone the base fit parameters so folds don't pollute each other's dictionaries
        fit_params = base_fit_params.copy()

        # Dynamically adding "eval_set"
        fit_params["eval_set"] = [(X_val_t, y_val)] #  Aligned with cleaned X_val_t

        if model_type == "cat":
            fit_params["cat_features"] = cat_features_idx

        # Absolutely clean, universal, and modular!
        model.fit(
            X_trn_t, y_trn,
            **fit_params
        )

        # Record the feature importance
        if i_fold == 1:
            feature_importances = np.zeros(X_trn_t.shape[1]) # dynamically sized after preprocessing
            feature_names = X_trn_t.columns

        feature_importances += model.feature_importances_ / CV_FOLDS

        # predict validation
        val_pred = model.predict_proba(X_val_t)[:, 1]
        oof_preds[val_idx] = val_pred

        fold_auc = roc_auc_score(y_val, val_pred)
        fold_aucs.append(fold_auc)
        logger.info("Fold %d AUC: %.5f", i_fold, fold_auc)

        # predict test
        test_preds += model.predict_proba(X_test_t)[:, 1] / CV_FOLDS

    # Results summary
    cv_auc = roc_auc_score(y_train, oof_preds)
    logger.info(
        "CV AUC: %.5f  |  Fold AUCs: %s  |  Std: %.5f",
        cv_auc,
        [f"{a:.4f}" for a in fold_aucs],
        np.std(fold_aucs),
    )

    # Save output
    oof_df = pd.DataFrame({
        ID_COL:    train_df[ID_COL].values,
        "OOF_PRED": oof_preds,
        TARGET_COL: y_train.values,
    })

    sub_df = pd.DataFrame({
        ID_COL:    test_df[ID_COL].values,
        TARGET_COL: test_preds,
    })

    fi_df = pd.DataFrame({
        'feature': feature_names,
        'importance': feature_importances
    }).sort_values("importance",ascending=False)

    _save_outputs(oof_df, sub_df, fi_df, '_'+model_type)
    return oof_df, sub_df


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _prepare_matrices(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Split into feature matrices, aligning columns between train and test."""

    test_df = test_df.copy()

    feature_cols = [
        c for c in train_df.columns
        if c not in (ID_COL, TARGET_COL)
    ]

    # Test must have the same feature columns, add missing ones and populate with NA
    missing_in_test = set(feature_cols) - set(test_df.columns)
    if missing_in_test:
        logger.warning(
            "Test is missing %d columns present in train: %s. "
            "Filling with NaN.",
            len(missing_in_test), sorted(missing_in_test),
        )
        for col in missing_in_test:
            test_df[col] = np.nan

    X_train = train_df[feature_cols].copy()
    y_train = train_df[TARGET_COL].astype(int)
    X_test  = test_df[feature_cols].copy()

    # Cast object columns to category — LightGBM handles these natively
    for col in X_train.select_dtypes("object").columns:
        X_train[col] = X_train[col].astype("category")
        X_test[col]  = X_test[col].astype("category")

    return X_train, y_train, X_test


def _save_outputs(oof_df: pd.DataFrame, sub_df: pd.DataFrame, fi_df: pd.DataFrame, model_name: str="") -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    oof_path = MODEL_DIR / f"oof_predictions{model_name}.csv"
    sub_path = MODEL_DIR / f"submission{model_name}.csv"
    oof_df.to_csv(oof_path, index=False)
    sub_df.to_csv(sub_path, index=False)
    logger.info("OOF predictions → %s", oof_path)
    logger.info("Submission       → %s", sub_path)

    # feature of importance
    #fi_path = MODEL_DIR / f"feature_importances{model_name}.csv"
    #fi_df.to_csv(fi_path, index=False)


def prepare_catboost_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ensures a DataFrame is fully compatible with CatBoost by explicitly
    converting all categorical/object variants into standardized strings.
    """
    df_clean = df.copy()

    for col in df_clean.columns:
        dtype = df_clean[col].dtype
        # Catch pandas Categories, standard objects, or raw strings
        if isinstance(dtype, pd.CategoricalDtype) or dtype in ['object', 'string', 'O']:
            df_clean[col] = df_clean[col].astype(str).fillna("MISSING")

    return df_clean


def initialize_model_and_params(model_type: str, random_seed: int = 42):
    """
    Factory function to instantiate the base GBDT classifier
    and set up its baseline static parameters.
    """
    if model_type == "lgb":
        from config import LGB_PARAMS, LGB_N_ESTIMATORS, LGB_EARLY_STOPPING
        import lightgbm as lgb
        model = lgb.LGBMClassifier(
            n_estimators=LGB_N_ESTIMATORS,
            **LGB_PARAMS)
        fit_params = {
            "callbacks": [
                lgb.early_stopping(LGB_EARLY_STOPPING, verbose=False),
                lgb.log_evaluation(100)
            ]
        }

    elif model_type == "cat":
        from config import CAT_PARAMS, CBT_ITERATION
        from catboost import CatBoostClassifier
        model = CatBoostClassifier(
            iterations=CBT_ITERATION,                  # CatBoost's name for n_estimators
            **CAT_PARAMS
        )
        fit_params = {
            "verbose": 100,
            "early_stopping_rounds": 50
        }

    else: # xgb
        from config import XGB_PARAMS, XGB_N_ESTIMATORS, XGB_EARLY_STOPPING
        import xgboost as xgb
        model = xgb.XGBClassifier(
            n_estimators=XGB_N_ESTIMATORS,             # Make sure to define total iterations
            early_stopping_rounds=XGB_EARLY_STOPPING,  # Structural rule goes here
            **XGB_PARAMS
        )
        fit_params = {
            "verbose": 100,
        }

    return model, fit_params
