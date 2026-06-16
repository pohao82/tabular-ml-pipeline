import pandas as pd
from config import DATA_RAW, ID_COL, NULL_THRESH, CUSTOM_MEMORY_RULES
from src.utils import (agg_numeric, agg_categorical,
                       convert_types, drop_nulls)


# 1 level agg
def build_prev_features() -> pd.DataFrame:

    previous = pd.read_csv(DATA_RAW/'previous_application.csv')
    previous = drop_nulls(previous, thresh=NULL_THRESH, keep_cols=[ID_COL, "SK_ID_PREV"])
    previous = convert_types(previous, custom_rules=CUSTOM_MEMORY_RULES ,print_info=True)
    previous_num_agg = agg_numeric(previous, ID_COL, 'previous')
    previous_cat_agg = agg_categorical(previous, ID_COL, 'previous')

    df = previous_num_agg
    df = df.merge(previous_cat_agg,  on=ID_COL)

    return df 
