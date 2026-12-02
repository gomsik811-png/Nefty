"""기준 전처리 예시: inf→결측, train 중앙값으로 결측 대체, 상수 컬럼 제거, 선택적 log1p."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..preprocess import NeftyPreprocessor


class BaselinePreprocessor(NeftyPreprocessor):
    PREPROCESS_ID = "baseline"

    def __init__(self, log1p: bool = False):
        self.log1p = log1p

    def _fit(self, X: pd.DataFrame, y=None):
        X = X.replace([np.inf, -np.inf], np.nan)
        self.medians_ = X.median()
        nunique = X.nunique(dropna=True)
        self.constant_columns_ = list(nunique[nunique <= 1].index)
        self.feature_names_ = [c for c in X.columns if c not in self.constant_columns_]
        self.nonneg_columns_ = [c for c in self.feature_names_ if X[c].min() >= 0] if self.log1p else []

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.replace([np.inf, -np.inf], np.nan).fillna(self.medians_)[self.feature_names_]
        if self.nonneg_columns_:
            X[self.nonneg_columns_] = np.log1p(X[self.nonneg_columns_].clip(lower=0))
        return X.astype("float32")

    def _transforms_spec(self) -> list[dict]:
        spec = [
            {"type": "replace_inf", "value": "nan"},
            {"type": "fillna", "strategy": "median", "fitted_on": "train"},
            {"type": "drop_constant", "columns": self.constant_columns_},
        ]
        if self.nonneg_columns_:
            spec.append({"type": "log1p", "columns": self.nonneg_columns_})
        return spec
