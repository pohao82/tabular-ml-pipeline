import pandas as pd
import numpy as np
import logging


def drop_nulls(df: pd.DataFrame,  thresh: float=1.0, keep_cols: list[str]=None ) -> pd.DataFrame:
    df = df.copy()

    logger = logging.getLogger(__name__)
    # -- Drop columns exceeding null threshold
    null_rates = df.isnull().mean()
    high_null = null_rates[null_rates > thresh].index.tolist()
    # Never drop ID or TARGET
    high_null = [c for c in high_null if c not in keep_cols]
    if high_null:
        logger.warning(
            "Dropping %d columns with null rate > %.0f%%: %s",
            len(high_null), thresh * 100, high_null,
        )
        df = df.drop(columns=high_null)
    return df
#mask = (df.isnull().mean() <= thresh) | df.columns.isin(keep_cols)
#high_null = set(df.columns[~mask]) - set(keep_cols)
#return df.loc[:, mask]

# Take from William Koehrsen for comparison (built-in corr())
def correlated_features(
    features: pd.DataFrame,
    threshold: float = 0.95
) -> tuple:

    logger = logging.getLogger(__name__)
    num_cols = features.select_dtypes("number").columns
    corr_matrix = features[num_cols].corr().abs()

    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [c for c in upper.columns if any(upper[c] > threshold)]

    logger.info("Dropped %d correlated features", len(to_drop))
    return to_drop


# accelerate with torch
import torch

def correlated_features_torch(features: pd.DataFrame,
                              threshold: float=0.95)->tuple:

    logger = logging.getLogger(__name__)
    num_cols = features.select_dtypes("number").columns

    # Conversion to raw numpy float32, then straight to GPU
    X_np = features[num_cols].to_numpy(dtype=np.float32, na_value=0.0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    X = torch.tensor(X_np, device=device)

    # Vectorized Normalization
    # dX^T/sigma(dX)
    X = X - X.mean(dim=0)
    X = X / (X.std(dim=0) + 1e-8)
    # FORCE Bessel's correction (N-1) using correction=1
    #X = X / (X.std(dim=0, correction=1) + 1e-8)

    # Fast Matrix Multiplication (on GPU)
    corr_matrix = (X.T @ X) / (X.shape[0] - 1) # average over number of data points
    corr_matrix = corr_matrix.abs()

    # Zero out lower triangle and diagonal
    upper = torch.triu(corr_matrix, diagonal=1)

    # VECTORIZED CHECK (avoid loops)
    # Find which columns have ANY row exceeding the threshold
    col_mask = (upper > threshold).any(dim=0)

    # Move only the final boolean array back to CPU
    drop_indices = torch.where(col_mask)[0].cpu().numpy()

    # Map indices back to column names
    to_drop = [num_cols[i] for i in drop_indices]

    logger.info("Dropped %d correlated features", len(to_drop))
    return to_drop


def agg_numeric(df, group_var, df_name, operations=["count", "mean", "max", "min", "sum"]):
    """
    Aggregates numeric columns in a DataFrame grouped by a specified variable.

    Computes summary statistics (e.g., count, mean, max, min, sum) for all numeric
    columns, grouped by `group_var`. Useful for feature engineering when creating
    one row of aggregated features per entity (e.g., per customer or per loan).

    Parameters
    ----------
    df : pd.DataFrame
        The input DataFrame containing the data to aggregate.

    group_var : str
        The column name to group by (e.g., 'SK_ID_CURR').

    df_name : str
        A prefix string added to all output column names to identify their source
        (e.g., 'bureau' produces columns like 'bureau_DAYS_CREDIT_mean').

    operations : list of str, optional
        Aggregation functions to apply. Supported values: 'count', 'mean', 'max',
        'min', 'sum'. Defaults to all five.

    Returns
    -------
    agg : pd.DataFrame
        A DataFrame indexed by `group_var`, where each row contains the aggregated
        statistics for all numeric columns. Column names follow the pattern
        ``{df_name}_{original_column}_{operation}`` (e.g., 'bureau_AMT_CREDIT_SUM_mean').

    """

    df_agg = (
        df.select_dtypes(include="number") # drop stings objects
        .groupby(group_var)
        .agg(operations)
    )

    # Dynamically flatten the columns using a list comprehension
    # groupby makes 'SK_ID_CURR' index, so it won't show up in columns
    df_agg.columns = [f"{df_name}_{col[0]}_{col[1]}" for col in df_agg.columns]

    # defragment
    df_agg = df_agg.copy()

    # Reset the index to turn SK_ID_CURR back into a column
    return df_agg.reset_index()

import re

def agg_categorical(df, group_var, df_name, operations= ['sum', 'mean']):
    """
    Aggregates one-hot encoded categorical columns in a DataFrame grouped by a specified variable.

    Applies summary operations (e.g., sum, mean) to all one-hot encoded categorical columns,
    grouped by `group_var`. The result yields one row per unique entity, where each column
    represents either the raw count or normalized frequency of a categorical value — useful
    for constructing feature sets in machine learning pipelines.

    Parameters
    ----------
    df : pd.DataFrame
        The input DataFrame containing one-hot encoded categorical columns to aggregate.

    group_var : str
        The column name to group by. Each unique value of this variable corresponds to
        exactly one row in the output (e.g., 'SK_ID_CURR' for per-customer aggregation).

    df_name : str
        A prefix string added to all output column names to identify their source
        (e.g., 'bureau' produces columns like 'bureau_CREDIT_TYPE_Consumer_sum').

    operations : list of str, optional
        Aggregation functions to apply to the encoded columns. Supported values: 'sum'
        (raw category counts) and 'mean' (normalized frequencies). Defaults to both.

    Returns
    -------
    categorical : pd.DataFrame
        A DataFrame indexed by `group_var` with one row per unique group. Column names
        follow the pattern ``{df_name}_{original_column}_{operation}``
        (e.g., 'bureau_CREDIT_ACTIVE_Active_mean').
    """

    # Select the columns
    obj_df = df.select_dtypes(include=['object', 'category'])

    # Check if there are actually any columns to dummy-encode!
    if obj_df.empty or obj_df.shape[1] == 0:
        # Return an empty dataframe with just the ID column so downstream merges don't break
        return pd.DataFrame(index=df.index).assign(**{id_col: df[id_col]})

    # Keep and one-hot encode only categorical columns
    df_categorical = pd.get_dummies(obj_df)

    # Add back the identifying id on the column
    df_categorical[group_var] = df[group_var]

    # Groupby the group var and calculate the sum and mean
    df_categorical = df_categorical.groupby(group_var).agg(operations)

    column_names = []

    # Iterate through the columns in level 0
    for var in df_categorical.columns.levels[0]:
        # Iterate through the stats in level 1
        for stat in operations:
            # Make a new column name
            column_names.append('%s_%s_%s' % (df_name, var, stat))

    df_categorical.columns = column_names

    # --- SANITIZE COLUMN NAMES FOR LIGHTGBM ---
    # This replaces spaces, punctuation, symbols, and JSON-like characters with '_'
    # LightGBM prefers simple alphanumeric characters and underscores.
    sanitized_columns = [
        re.sub(r"[\[\]\{\}\:,\s\"'/\\?+\-*%@#\$^&()!`~|<>.;=]", "_", col)
        for col in df_categorical.columns
    ]

    # Optional: Clean up multiple consecutive underscores introduced by the regex
    sanitized_columns = [re.sub(r"__+", "_", col).strip("_") for col in sanitized_columns]

    df_categorical.columns = sanitized_columns
    df_categorical = df_categorical.copy()

    return df_categorical.reset_index()

import gc
def agg_two_stage(df, group_vars, df_names):
    """
    Performs a two-stage aggregation to roll loan-level data up to the client level.

    First aggregates numeric columns by a loan-level identifier (e.g., 'SK_ID_PREV'),
    then re-aggregates those results by a client-level identifier (e.g., 'SK_ID_CURR').
    This two-pass approach preserves signal across nested hierarchies (multiple loans
    per client) that a single groupby would flatten incorrectly.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame containing data at the loan level, where multiple rows
        may share the same loan ID and multiple loans may belong to the same client.

    group_vars : list of str, length 2
        A pair of column names defining the two aggregation stages, ordered from
        the lower to the higher level of the hierarchy.
        - ``group_vars[0]`` — loan-level grouping variable (e.g., 'SK_ID_PREV')
        - ``group_vars[1]`` — client-level grouping variable (e.g., 'SK_ID_CURR')

    df_names : list of str, length 2
        Prefix strings for column naming at each stage, matching the order of
        ``group_vars``.
        - ``df_names[0]`` — prefix for loan-level aggregated columns (e.g., 'cash')
        - ``df_names[1]`` — prefix for client-level aggregated columns (e.g., 'client')

    Returns
    -------
    df_client : pd.DataFrame
        A DataFrame indexed by ``group_vars[1]`` with one row per unique client.
        All numeric columns are aggregated across both stages, with column names
        following the pattern ``{df_names[1]}_{df_names[0]}_{original_column}_{operation}``.
    """

    # Aggregate the numeric columns
    df_num_agg = agg_numeric(df, group_var = group_vars[0], df_name = df_names[0])

    # If there are categorical variables
    if any(df.dtypes == 'category'):

        # Count the categorical columns
        df_cate_agg = agg_categorical(df, group_var = group_vars[0], df_name = df_names[0])

        # Merge the numeric and categorical
        df_by_var1 = df_cate_agg.merge(df_num_agg, on = group_vars[0], how = 'outer')

        del df_num_agg, df_cate_agg
        gc.collect()

    # No categorical variables
    else:
        # Merge to get the client id in dataframe
        df_by_var1 = df_num_agg

        del df_num_agg
        gc.collect()

    # Improve -  Ensure each loan ID maps to its client ID exactly ONCE since the pairs serve as child-parent map
    id_mapping = df[[group_vars[0], group_vars[1]]].drop_duplicates()

    # Merge to get the client id safely
    df_by_var1 = df_by_var1.merge(id_mapping, on = group_vars[0], how = 'left')

    # Remove the loan id
    df_by_var1 = df_by_var1.drop(columns = [group_vars[0]])

    # Aggregate numeric stats by column
    df_by_var2 = agg_numeric(df_by_var1, group_var = group_vars[1], df_name = df_names[1])

    del df, df_by_var1
    gc.collect()

    return df_by_var2


# Memory management
import sys

def return_size(df):
    """Return size of dataframe in gigabytes"""
    return round(sys.getsizeof(df) / 1e9, 2)


# Inspired by the original Will Koehrsen's memory script
def convert_types(df, custom_rules=None, print_info=False):
    df = df.copy()
    original_memory = df.memory_usage(deep=True).sum()

    # Define General, Reusable Rules
    default_rules = {
        'floats': (
            lambda c, s: pd.api.types.is_float_dtype(s),
            np.float32
        ),
        'integers': (
            lambda c, s: pd.api.types.is_integer_dtype(s),
            np.int32
        ),
        'boolean_mapping': (
            lambda c, s: set(s.dropna().unique()).issubset({0, 1}),
            bool
        ),
        'categorical': (
            lambda c, s: (pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)) and s.nunique() < len(s),
            'category'
        )
    }

    # Merge Custom Rules: Custom rules go first
    combined_rules = {}
    if custom_rules:
        combined_rules.update(custom_rules)
    combined_rules.update(default_rules)

    # Apply Rules dynamically
    for col_name in df.columns:
        series = df[col_name]

        for rule_name, (condition, transformation) in combined_rules.items():
            if condition(col_name, series):
                if callable(transformation):
                    df[col_name] = transformation(series)
                else:
                    df[col_name] = series.astype(transformation)
                break  # Exit rule loop once the first matching rule triggers

    new_memory = df.memory_usage(deep=True).sum()
    if print_info:
        print(f'Original Memory Usage: {original_memory / (1024**3):.2f} GB.')
        print(f'New Memory Usage: {new_memory / (1024**3):.2f} GB.')

    return df


def categorize_columns(categories_blueprint, ohe_threshold=10, ordinal_keywords=[]):
    """
    Partitions categorical columns into Ordinal, One-Hot, and Target encoding groups
    based on naming keywords and cardinality.
    """

    categorized = {
        "ordinal": [],
        "ohe": [],
        "target": []
    }

    for col, levels in categories_blueprint.items():
        # Check for ordinal indicators (case-insensitive flag is safer)
        col_upper = col.upper()
        if any(keyword in col_upper for keyword in ordinal_keywords):
            categorized["ordinal"].append(col)

        # Check cardinality for OHE vs Target Encoding
        elif len(levels) <= ohe_threshold:
            categorized["ohe"].append(col)

        else:
            categorized["target"].append(col)

    return categorized
