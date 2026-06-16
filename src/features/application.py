"""
src/features/application.py

Phase 1 feature module: application_train.csv + application_test.csv only.

Contract
--------
  build_application_features(dataset) -> pd.DataFrame
    - Exactly one row per SK_ID_CURR.
    - SK_ID_CURR is a plain column, not the index.
    - All engineered columns are prefixed APP_.
    - TARGET is present only in the "train" dataset; absent in "test".
    - No raw source columns remain (cleaned or dropped).

This module does three things, in order:
  1. Load + validate        — catch schema drift early.
  2. Clean                  — fix known anomalies; drop junk columns.
  3. Engineer features      — ratios, flags, domain-derived numerics.

Nothing in this file does train/test imputation fitting.
Fitting happens in model.py (inside a Pipeline, on train only).
"""

import logging

import pandas as pd
import numpy as np
from src.utils import drop_nulls

from config import (
    DROP_COLS,
    ID_COL,
    TARGET_COL,
    NULL_THRESH,
    TEST_FILE,   # "application_train.csv"
    TRAIN_FILE,  # "application_test.csv"
)

logger = logging.getLogger(__name__)

# DAYS_* columns are negative integers (days before application).
# Flip sign so "larger = longer ago" is intuitive.
DAYS_COLS = [
    "DAYS_BIRTH",
    "DAYS_EMPLOYED",
    "DAYS_REGISTRATION",
    "DAYS_ID_PUBLISH",
    "DAYS_LAST_PHONE_CHANGE",
]

# DAYS_EMPLOYED = 365243 is a sentinel for "unemployed / not applicable".
# Leaving it in corrupts any model that sees DAYS_EMPLOYED as numeric.
DAYS_EMPLOYED_ANOMALY = 365_243


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def build_application_features( dataset: str,) -> pd.DataFrame:
    """
    Main entry point.

    Parameters
    ----------
    dataset : source file to load. (TEST_FILE, TRAIN_FILE)

    Returns
    -------
    pd.DataFrame
        One row per SK_ID_CURR, cleaned and feature-engineered.
    """
    raw = pd.read_csv(dataset)
    # drop columns with too many nulls right away
    raw = drop_nulls(raw, thresh=NULL_THRESH, keep_cols=[ID_COL, TARGET_COL])
    #cleaned = _fix_anomalies(raw)
    cleaned = _clean(raw) # clean + fix anomalies
    featured = _domain_engineer(cleaned)

    #_validate_output(featured, dataset)
    logger.info(
        "build_application_features(%s): %d rows, %d columns",
        dataset, len(featured), featured.shape[1],
    )
    return featured


# ---------------------------------------------------------------------------
# Clean
# ---------------------------------------------------------------------------

def _clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Drop explicitly unwanted columns (document flag columns with low variance)
    cols_to_drop = [c for c in DROP_COLS if c in df.columns]
    df = df.drop(columns=cols_to_drop)
    logger.debug("Dropped %d pre-specified columns", len(cols_to_drop))

    # -- Fix DAYS_EMPLOYED anomaly
    # Replace with NaN so imputation can handle it uniformly downstream.
    if "DAYS_EMPLOYED" in df.columns:
        n_anomalous = (df["DAYS_EMPLOYED"] == DAYS_EMPLOYED_ANOMALY).sum()
        if n_anomalous > 0:
            logger.info(
                "Replacing %d DAYS_EMPLOYED (365243) with NaN",
                n_anomalous,
            )
            df["DAYS_EMPLOYED"] = df["DAYS_EMPLOYED"].replace(
                DAYS_EMPLOYED_ANOMALY, np.nan
            )

    # -- Flip sign on DAYS_* columns so values are positive
    # "300 days before application" becomes 300 (not -300).
    for col in DAYS_COLS:
        if col in df.columns:
            df[col] = df[col].abs()

    # -- Encode binary gender: F→0, M→1, XNA→NaN
    if "CODE_GENDER" in df.columns:
        df["CODE_GENDER"] = (
            df["CODE_GENDER"]
            .replace({"F": 0, "M": 1, "XNA": np.nan})
            .astype("Int8")
        )

    return df


# ---------------------------------------------------------------------------
#  Engineer domain-derived features 
# ---------------------------------------------------------------------------

def _domain_engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    #  Domain knowledge: Ratio features to create: (numerator, denominator, output_name)
    RATIO_FEATURES = [
        ("AMT_CREDIT",      "AMT_INCOME_TOTAL", "APP_CREDIT_INCOME_RATIO"),
        ("AMT_ANNUITY",     "AMT_INCOME_TOTAL", "APP_ANNUITY_INCOME_RATIO"),
        ("AMT_ANNUITY",     "AMT_CREDIT",       "APP_ANNUITY_CREDIT_RATIO"),
        ("AMT_GOODS_PRICE", "AMT_CREDIT",       "APP_GOODS_CREDIT_RATIO"),
    ]

    # check whether the columns still exist because they might be pruned out 

    # -- Ratio features (defined in config — easy to extend without touching this file)
    for num, denom, name in RATIO_FEATURES:
        if num in df.columns and denom in df.columns:
            df[name] = df[num] / df[denom].replace(0, np.nan)

    # -- Age in years (DAYS_BIRTH already flipped to positive by _clean)
    if "DAYS_BIRTH" in df.columns:
        df["APP_AGE_YEARS"] = df["DAYS_BIRTH"] / 365.25

    # -- Employment length in years
    if "DAYS_EMPLOYED" in df.columns:
        df["APP_EMPLOYED_YEARS"] = df["DAYS_EMPLOYED"] / 365.25

    # -- Employment ratio: how long employed relative to age
    if {"APP_EMPLOYED_YEARS", "APP_AGE_YEARS"}.issubset(df.columns):
        df["APP_EMPLOYMENT_AGE_RATIO"] = (
            df["APP_EMPLOYED_YEARS"] / df["APP_AGE_YEARS"].replace(0, np.nan)
        )

    # -- Income per family member
    if {"AMT_INCOME_TOTAL", "CNT_FAM_MEMBERS"}.issubset(df.columns):
        df["APP_INCOME_PER_PERSON"] = (
            df["AMT_INCOME_TOTAL"] / df["CNT_FAM_MEMBERS"].replace(0, np.nan)
        )

    # -- EXT_SOURCE mean (effective)
    ext_cols = [c for c in ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]
                if c in df.columns]
    if ext_cols:
        df["APP_EXT_SOURCE_MEAN"] = df[ext_cols].mean(axis=1)
        df["APP_EXT_SOURCE_MIN"]  = df[ext_cols].min(axis=1)
        df["APP_EXT_SOURCE_STD"]  = df[ext_cols].std(axis=1)

    # -- Flag: annuity > 50% of monthly income (financial stress indicator)
    if {"AMT_ANNUITY", "AMT_INCOME_TOTAL"}.issubset(df.columns):
        monthly_income = df["AMT_INCOME_TOTAL"] / 12
        df["APP_FLAG_HIGH_ANNUITY_BURDEN"] = (
            (df["AMT_ANNUITY"] / monthly_income.replace(0, np.nan)) > 0.5
        ).astype("Int8")

    # -- Drop the raw DAYS_* source columns now that we have derived features
    raw_days_to_drop = [c for c in DAYS_COLS if c in df.columns]
    df = df.drop(columns=raw_days_to_drop)

    return df


# ---------------------------------------------------------------------------
# Validate output
# ---------------------------------------------------------------------------

def _validate_output(df: pd.DataFrame, dataset: str) -> None:
    """Sanity-check the output contract before returning."""

    # One row per SK_ID_CURR
    if df[ID_COL].duplicated().any():
        raise RuntimeError(
            f"[{dataset}] Output duplicate {ID_COL} values found."
        )

    # TARGET present in train, absent in test
    if dataset == TRAIN_FILE and TARGET_COL not in df.columns:
        raise RuntimeError("[train] TARGET column missing from output.")
    if dataset == TEST_FILE and TARGET_COL in df.columns:
        raise RuntimeError("[test] TARGET column must not appear in test output.")

    # No all-null columns slipped through
    all_null = [c for c in df.columns if df[c].isnull().all()]
    if all_null:
        logger.warning("[%s] All-null columns in output: %s", dataset, all_null)
