import pandas as pd
from config import DATA_RAW, ID_COL, NULL_THRESH, CUSTOM_MEMORY_RULES
from src.utils import (agg_numeric, agg_categorical, agg_two_stage,
                       convert_types, drop_nulls)


def build_cash_features() -> pd.DataFrame:

    cash = pd.read_csv(DATA_RAW/'POS_CASH_balance.csv')
    cash = convert_types(cash, custom_rules=CUSTOM_MEMORY_RULES, print_info=True)

    # Two level aggregation
    cash_by_client = agg_two_stage(cash, group_vars = ['SK_ID_PREV', ID_COL], df_names = ['cash', 'client'])

    return cash_by_client


def build_credit_features() -> pd.DataFrame:

    credit = pd.read_csv(DATA_RAW/'credit_card_balance.csv')
    credit = convert_types(credit, custom_rules=CUSTOM_MEMORY_RULES, print_info=True)

    # Two level aggregation
    credit_by_client = agg_two_stage(credit, group_vars = ['SK_ID_PREV', ID_COL], df_names = ['credit', 'client'])

    return credit_by_client


def build_installment_features() -> pd.DataFrame:

    installments = pd.read_csv(DATA_RAW/'installments_payments.csv')
    installments = convert_types(installments, custom_rules=CUSTOM_MEMORY_RULES, print_info = True)

    # Two level aggregation
    install_by_client = agg_two_stage(installments, group_vars = ['SK_ID_PREV', ID_COL], df_names = ['installments', 'client'])

    return install_by_client
