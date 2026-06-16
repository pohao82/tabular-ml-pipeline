"""
src/merge.py

Assembles the master feature table by left-joining all feature modules
onto the application table.

Rules
-----
  - This file does NO feature engineering or cleaning.
  - Each feature module is responsible for returning exactly one row per SK_ID_CURR.
  - Adding Phase 2 features means adding one line to _FEATURE_BUILDERS.

"""

import logging
from typing import Literal

import pandas as pd
from pathlib import Path

from config import ID_COL, TARGET_COL
from src.features.application  import build_application_features
from src.features.bureau       import build_bureau_features
from src.features.previous_app import build_prev_features
from src.features.cash_balance import build_cash_features, build_credit_features, build_installment_features

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Feature builder registry
# ---------------------------------------------------------------------------
_FEATURE_BUILDERS = [
    build_bureau_features,
    build_prev_features,
    build_cash_features,
    build_credit_features,
    build_installment_features,
]


def build_master_table(path_train: Path, path_test: Path=None) -> tuple:
    """
    Returns the master feature table for the requested dataset.

    Parameters
    ----------
    path_train
    path_test

    Returns
    -------
    pd.DataFrame
        One row per SK_ID_CURR.
        TARGET column present for "train", absent for "test".
    """
    # build main tables for train and test sets
    master_train = build_application_features(path_train)  # the main table

    master_test = []
    if path_test:
        master_test = build_application_features(path_test)  # the main table

    logger.info("Base table: %d rows × %d cols", *master_train.shape)

    # adding features
    for build_fn in _FEATURE_BUILDERS:
        name = build_fn.__name__
        features = build_fn()

        # Enforce contract before merging
        if ID_COL not in features.columns:
            raise ValueError(f"{name} output is missing '{ID_COL}'.")
        if features[ID_COL].duplicated().any():
            raise ValueError(f"{name} output has duplicate '{ID_COL}' values.")
        if TARGET_COL in features.columns:
            raise ValueError(f"{name} output must not contain '{TARGET_COL}'.")

        # append to master dataframe
        before_cols = master_train.shape[1]
        master_train = master_train.merge(features, on=ID_COL, how="left")
        if path_test:
            before_cols = master_test.shape[1]
            master_test = master_test.merge(features, on=ID_COL, how="left")

        added_cols = master_train.shape[1] - before_cols
        logger.info("Merged %-30s → +%d columns", name, added_cols)

    logger.info("Master table (%s): %d rows × %d cols", path_train, *master_train.shape)
    return master_train, master_test
