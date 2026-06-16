import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from scipy.optimize import minimize

# Gather saved Out-of-Fold prediction columns and true targets
input_path = 'models/'

xgb = pd.read_csv(f'{input_path}oof_predictions_xgb.csv')
lgb = pd.read_csv(f'{input_path}oof_predictions_lgb.csv')
cbm = pd.read_csv(f'{input_path}oof_predictions_cat.csv')

y_true = xgb.loc[:,['TARGET']]
oof_xgb = xgb.loc[:,['OOF_PRED']]
oof_lgb = lgb.loc[:,['OOF_PRED']]
oof_cat = cbm.loc[:,['OOF_PRED']]

# Define an optimization function to maximize AUC
def obj_func(weights):
    # Force weights to normalize (sum to 1)
    w = weights / np.sum(weights)
    blend_preds = (w[0] * oof_xgb) + (w[1] * oof_lgb) + (w[2] * oof_cat)
    # Minimize negative AUC (which maximizes positive AUC)
    return -roc_auc_score(y_true, blend_preds)

# 3. Find the perfect weights using Scipy (initialize with equal weights ~ 0.333)
res = minimize(obj_func, x0=[0.33, 0.34, 0.33], method='Nelder-Mead')
best_weights = res.x / np.sum(res.x)

print(f"Optimal Weights -> XGB: {best_weights[0]:.3f} | LGB: {best_weights[1]:.3f} | CAT: {best_weights[2]:.3f}")
print(f"Optimized OOF Blend AUC: {-res.fun:.5f}")

# test set for submission
sub_xgb = pd.read_csv(f'{input_path}submission_xgb.csv')
sub_lgb = pd.read_csv(f'{input_path}submission_lgb.csv')
sub_cat = pd.read_csv(f'{input_path}submission_cat.csv')

sk_id = sub_xgb['SK_ID_CURR']
test_preds_xgb = sub_xgb['TARGET']
test_preds_lgb = sub_lgb['TARGET']
test_preds_cat = sub_cat['TARGET']

# Apply the optimal ensemble weights to the accumulated test predictions
final_test_preds = (best_weights[0] * test_preds_xgb) + (best_weights[1] * test_preds_lgb) + (best_weights[2] * test_preds_cat)

# Create the final submission DataFrame
submission_df = pd.DataFrame({
    'SK_ID_CURR': sk_id,
    'TARGET': final_test_preds
})

# Save to disk
submission_df.to_csv('submission_ensemble.csv', index=False)
print("Submission successfully generated")
