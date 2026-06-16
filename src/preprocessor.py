
# ---------------------------------------------------------------------------
# Custom transformer: median impute numerics, mode impute + encode categoricals
# Kept as a single class to avoid ColumnTransformer nesting.
# ---------------------------------------------------------------------------
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder
import numpy as np
import pandas as pd

# BaseEstimator and TransformerMixin are only needed to be by Scikit-learn Pipeline not the
# Otherwise the Class MedianCatImputer works on it's own

class TabularPreprocessor(BaseEstimator, TransformerMixin):
    """
    A unified tabular preprocessor capable of handling:
    - Numeric columns (Median Imputation)
    - Low-Cardinality Categoricals (Most Frequent + One-Hot Encoding)
    - Ordered/Hierarchical Categoricals (Most Frequent + Ordinal Encoding)
    - High-Cardinality Categoricals (Smoothed Target Encoding)
    """
    def __init__(self,
                 ohe_cols: list[str] = None,
                 ord_cols: list[str] = None,
                 tar_cols: list[str] = None,
                 categories_dict: dict[str, list] = None,
                 smoothing: int = 10):

        self.ohe_cols = ohe_cols or []
        self.ord_cols = ord_cols or []
        self.tar_cols = tar_cols or []
        self.categories_dict = categories_dict or {}
        self.smoothing = smoothing

        # Core Sub-Imputers
        self._num_imputer = SimpleImputer(strategy="median")
        self._cat_imputer_mf = SimpleImputer(strategy="most_frequent")
        self._cat_imputer_tar = SimpleImputer(strategy="constant", fill_value="MISSING")

        # 1. Setup One-Hot Encoder safely using pre-defined global levels
        ohe_levels = [self.categories_dict[c] for c in self.ohe_cols] if self.categories_dict else "auto"
        self._ohe_enc = OneHotEncoder(categories=ohe_levels, handle_unknown="ignore", sparse_output=False)

        # 2. Setup Ordinal Encoder
        self._ord_enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)

        # 3. Target Encoding Dictionary Maps
        self.target_maps_ = {}
        self.global_mean_ = 0.0

    def fit(self, X: pd.DataFrame, y: pd.Series = None):
        all_cats = set(self.ohe_cols + self.ord_cols + self.tar_cols)
        self._num_cols = [c for c in X.columns if c not in all_cats]

        # Fit Numerics
        if self._num_cols:
            self._num_imputer.fit(X[self._num_cols])

        # Fit One-Hot Component
        if self.ohe_cols:
            self._cat_imputer_mf.fit(X[self.ohe_cols])
            imputed_ohe = self._cat_imputer_mf.transform(X[self.ohe_cols])
            self._ohe_enc.fit(imputed_ohe)
            self._ohe_feature_names = self._ohe_enc.get_feature_names_out(self.ohe_cols).tolist()

        # Fit Ordinal Component
        if self.ord_cols:
            # We reuse the most_frequent imputer strategy for ordinals
            imputed_ord = X[self.ord_cols].astype(str).fillna("MISSING")
            self._ord_enc.fit(imputed_ord)

        # Fit Target Encoding Component (Requires y!)
        if self.tar_cols and y is not None:
            imputed_tar = pd.DataFrame(
                self._cat_imputer_tar.fit_transform(X[self.tar_cols]),
                columns=self.tar_cols, index=X.index
            )
            self.global_mean_ = y.mean()
            self.target_maps_ = {}

            for col in self.tar_cols:
                stats = y.groupby(imputed_tar[col]).agg(['count', 'mean'])
                counts = stats['count']
                means = stats['mean']
                smoothed = (counts * means + self.smoothing * self.global_mean_) / (counts + self.smoothing)
                self.target_maps_[col] = smoothed.to_dict()

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        processed_blocks = []

        # Extract and transform numeric features
        if self._num_cols:
            X_num = pd.DataFrame(self._num_imputer.transform(X[self._num_cols]), columns=self._num_cols, index=X.index)
            processed_blocks.append(X_num)

        # Transform One-Hot Features
        if self.ohe_cols:
            imputed_ohe = self._cat_imputer_mf.transform(X[self.ohe_cols])
            ohe_mat = self._ohe_enc.transform(imputed_ohe)
            X_ohe = pd.DataFrame(ohe_mat, columns=self._ohe_feature_names, index=X.index)
            processed_blocks.append(X_ohe)

        # Transform Ordinal Features
        if self.ord_cols:
            imputed_ord = X[self.ord_cols].astype(str).fillna("MISSING")
            ord_mat = self._ord_enc.transform(imputed_ord)
            X_ord = pd.DataFrame(ord_mat, columns=self.ord_cols, index=X.index)
            processed_blocks.append(X_ord)

        # Transform Target Encoded Features
        if self.tar_cols:
            imputed_tar = pd.DataFrame(
                self._cat_imputer_tar.transform(X[self.tar_cols]),
                columns=self.tar_cols, index=X.index
            )
            X_tar = pd.DataFrame(index=X.index)
            for col in self.tar_cols:
                X_tar[col] = imputed_tar[col].map(self.target_maps_[col]).fillna(self.global_mean_).astype(np.float64)
            processed_blocks.append(X_tar)

        # Cleanly concatenate all blocks side-by-side
        return pd.concat(processed_blocks, axis=1)

    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)
