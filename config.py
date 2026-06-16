"""
config.py — single source of truth for paths, constants, and hyperparameters.

Rules:
  - No business logic here.
  - Anything that changes per-run should be a CLI arg; config holds the *defaults*.
  - Import this module everywhere; never hardcode a path or magic number elsewhere.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT           = Path(__file__).parent
DATA_RAW       = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODEL_DIR      = ROOT / "models"

# Main source files
TRAIN_FILE = DATA_RAW / "application_train.csv"
TEST_FILE  = DATA_RAW / "application_test.csv"

# ---------------------------------------------------------------------------
# Column contracts
# ---------------------------------------------------------------------------
TARGET_COL = "TARGET"
ID_COL     = "SK_ID_CURR"

# Columns dropped immediately on load (admin / leakage)
DROP_COLS = [
    "FLAG_DOCUMENT_2",
    "FLAG_DOCUMENT_4",
]

# ---------------------------------------------------------------------------
# Cleaning thresholds
# ---------------------------------------------------------------------------

# Drop any column whose null rate exceeds this threshold.
NULL_THRESH = 0.9

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
RANDOM_SEED = 42
TEST_SIZE   = 0.2
CV_FOLDS    = 5

# lgithGBM
LGB_PARAMS = {
    "objective":         "binary",
    "metric":            "auc",
    "learning_rate":     0.05,
    "num_leaves":        31,
    "min_child_samples": 20,
    "feature_fraction":  0.8,
    "bagging_fraction":  0.8,
    "bagging_freq":      5,
    "reg_alpha":         0.1,
    "reg_lambda":        0.1,
    "verbose":           -1,
    "n_jobs":            -1,
    "random_state":      RANDOM_SEED,
}
LGB_N_ESTIMATORS   = 1000
LGB_EARLY_STOPPING = 50

# catboost
CAT_PARAMS = {
    "objective":        'Logloss',
    "eval_metric":      'AUC',
    "learning_rate":    0.05,
    "depth":            6,       # CatBoost's name for max_depth
    "task_type":        'GPU',   # Automatically taps into your Blackwell GB10!
    "random_seed":      RANDOM_SEED,
}
CBT_ITERATION = 1000

# xgboost
XGB_PARAMS = {
    "objective":        'binary:logistic',
    "eval_metric":      'auc',   #  Align directly with the competition metric
    "learning_rate":    0.05,
    "max_depth":        6,       #  Shallow trees = faster
    "tree_method":      'hist',  #  Binning = much faster
    "subsample":        0.8,     #  Row sampling = faster
    "colsample_bytree": 0.8,     #  Feature sampling = faster
    "device":           'cuda',  #  Leverages Kaggle's free GPUs
    "random_state":     RANDOM_SEED,
}
XGB_N_ESTIMATORS = 1000
XGB_EARLY_STOPPING = 50

# topic-specific rules for memory optimization
CUSTOM_MEMORY_RULES = {
    'id_columns': (
        lambda c, s: 'SK_ID' in c, 
        lambda s: s.fillna(0).astype('int32')  # Pandas handles 'int32' strings natively
    )
}
