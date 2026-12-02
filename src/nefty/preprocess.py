"""전처리기 기본 클래스. sklearn Pipeline에 넣어 모델과 함께 저장한다 (IO_SCHEMA ②-1)."""

from __future__ import annotations

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from . import config
from .data import non_feature_columns


class NeftyPreprocessor(BaseEstimator, TransformerMixin):
    """원본 레코드(DataFrame) → 모델 입력 특성 행렬.

    - fit은 train 데이터에서만 호출한다.
    - transform은 원본 컬럼이 그대로 들어와도 동작해야 한다 (서비스는 원본 레코드만 보냄).
    - 하위 클래스는 `PREPROCESS_ID`, `_fit`, `_transform`, `_transforms_spec`을 구현한다.
    """

    PREPROCESS_ID = "base"

    def fit(self, X: pd.DataFrame, y=None):
        drop = set(non_feature_columns())
        cols = [c for c in X.columns if c not in drop]
        self.input_columns_ = [c for c in cols if pd.api.types.is_numeric_dtype(X[c])]
        self.dropped_columns_ = sorted(drop & set(X.columns)) + sorted(set(cols) - set(self.input_columns_))
        self._fit(X[self.input_columns_], y)
        return self

    def transform(self, X: pd.DataFrame):
        missing = [c for c in self.input_columns_ if c not in X.columns]
        if missing:
            raise KeyError(f"MISSING_FEATURE: {missing[:10]}")
        return self._transform(X[self.input_columns_].copy())

    # ---- 하위 클래스 구현 ----
    def _fit(self, X: pd.DataFrame, y=None):
        self.feature_names_ = list(X.columns)

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.feature_names_]

    def _transforms_spec(self) -> list[dict]:
        return []

    # ---- 명세 ----
    def manifest(self) -> dict:
        return {
            "preprocess_id": self.PREPROCESS_ID,
            "raw_schema": config.RAW_SCHEMA_VERSION,
            "label_map": config.LABEL_VERSION,
            "classes": config.CLASSES,
            "dropped_columns": self.dropped_columns_,
            "features": list(self.feature_names_),
            "transforms": self._transforms_spec(),
            "params": self.get_params(),
        }
