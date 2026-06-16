"""
Usage
-----
    python run.py

What it does
------------
    1. Builds train and test feature tables.
    2. Trains a LightGBM model with stratified k-fold CV.
    3. Saves OOF predictions and a submission CSV to models/.
"""

import logging
import sys

from src.merge import build_master_table
from src.model import train_and_evaluate
from src.utils import correlated_features, correlated_features_torch
import pandas as pd

from config import (
    TEST_FILE,   # "application_train.csv"
    TRAIN_FILE,  # "application_test.csv"
    ID_COL,      # unique identifier
    TARGET_COL,
    MODEL_DIR    # output directory (oof predictions, submissions)
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


def main() -> None:

    logger.info("Building master tables...")
    train_df, test_df = build_master_table(path_train=TRAIN_FILE,
                                           path_test=TEST_FILE)

    # --- Feature selections ---
    # * Hight collinear correlation
    logger.info("Calculate and drop correlated features")
    to_drop_corr = correlated_features_torch(features=train_df.drop(columns=[ID_COL, TARGET_COL]),
                                       threshold=0.99)

    # * Low feature of importance
    fi_file = MODEL_DIR / "feature_importances.csv"
    to_drop_fi = []
    #if fi_file.is_file():
    #    importance_df = pd.read_csv(fi_file)
    #    fi_threshold = 0
    #    to_drop_fi = importance_df[importance_df["importance"] == fi_threshold]["feature"].tolist()

    to_drop = set(to_drop_fi) | set(to_drop_corr)
    logger.info("drop %s low FI columns, %s high correlated features -> total %s columns",
                len(to_drop_fi), len(to_drop_corr), len(to_drop))

    train_df = train_df.drop(columns=to_drop)
    test_df = test_df.drop(columns=to_drop)

    logger.info("Training model...")

    models = ["lgb","cat","xgb"]
    for model in models:
        oof_df, sub_df = train_and_evaluate(train_df, test_df, model_type=model)

    logger.info("Done. Submission shape: %s", sub_df.shape)


if __name__ == "__main__":
    main()
