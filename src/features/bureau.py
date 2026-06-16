import pandas as pd
from config import DATA_RAW, ID_COL, NULL_THRESH
from src.utils import agg_numeric, agg_categorical, drop_nulls


def build_bureau_features() -> pd.DataFrame:

    bureau = pd.read_csv(DATA_RAW / 'bureau.csv')
    bureau_balance = pd.read_csv(DATA_RAW / 'bureau_balance.csv')

    bureau = drop_nulls(bureau, thresh=NULL_THRESH, keep_cols=[ID_COL, "SK_ID_BUREAU"])
    bureau_balance = drop_nulls(bureau_balance, thresh=NULL_THRESH, keep_cols=[ID_COL, "SK_ID_BUREAU"])

    # --- Bureau ---
    # Aggregated Stats of Bureau Dataframe
    bureau_agg = agg_numeric(bureau.drop(columns=['SK_ID_BUREAU']), group_var=ID_COL, df_name='bureau')

    # Counts Bureau DF
    bureau_counts = agg_categorical(bureau, group_var=ID_COL, df_name='bureau')

    # --- Bureau_Balance ---
    # Aggregated stats by loan ('SK_ID_BUREAU')
    # Bureau_balance doesn't know SK_ID_CURR
    bureau_balance_agg = agg_numeric(bureau_balance, group_var='SK_ID_BUREAU', df_name='bureau_balance')

    # Value counts by loan
    bureau_balance_counts = agg_categorical(bureau_balance, group_var='SK_ID_BUREAU', df_name='bureau_balance')

    # Dataframe grouped by the previous loan 'SK_ID_BUREAU'
    # how='outer' → keep all rows from both sides, even if some IDs only exist in one DataFrame. Missing matches become NaN. Keep track of that loan actually exists
    bureau_by_loan = bureau_balance_agg.merge(
        bureau_balance_counts, 
        on='SK_ID_BUREAU', 
        how='outer')

    # Merge to include the SK_ID_CURR (assign parents SK_ID_CURR to children SK_ID_BUREAU for 2nd level aggregation) 
    # left join -> always keep the original rows
    bureau_by_loan = bureau[['SK_ID_BUREAU', ID_COL]].merge(
        bureau_by_loan, 
        on='SK_ID_BUREAU', 
        how='left')

    # Aggregate the stats for each client ID_COL
    bureau_balance_by_client = agg_numeric(bureau_by_loan.drop(columns=['SK_ID_BUREAU']), group_var=ID_COL, df_name='client')

    df = bureau_agg
    df = df.merge(bureau_counts, on=ID_COL, how="left")
    df = df.merge(bureau_balance_by_client, on=ID_COL, how="left")

    return df
