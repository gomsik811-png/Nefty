"""sklearn 호환 전처리기: 기준선 `raw`와 후보 `myeonghyun_direction`.

- 수성 브랜치의 `NeftyPreprocessor`와 같은 인터페이스(fit/transform/manifest, PREPROCESS_ID)를 따른다.
  develop에 아직 `src/nefty`가 없어 import하지 않고 독립 구현했다. 병합 후에는 `REGISTRY`에 등록만 하면 된다.
- 전처리기는 모델과 한 Pipeline으로 저장(joblib)되므로, 서비스는 원본 레코드만 넣으면 학습 때와 같은
  변환을 다시 쓴다: `pipeline.predict_proba(pd.DataFrame(raw_records))`.
- 실제 라벨·원본 파일명·재생 순서 등 `META_COLUMNS`는 입력 목록에 들어오면 fit 단계에서 거부한다.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from .columns import CLASSES, META_COLUMNS, RAW_FEATURES_V1
from .direction import DIRECTION_FEATURES, DIRECTION_INPUTS, add_direction_features


class RawPreprocessor(BaseEstimator, TransformerMixin):
    """기준선: 원본 숫자 특성을 그대로 쓰고 inf만 결측으로 바꾼다 (수성 `raw`와 같은 정리).

    Args:
        input_columns: 모델이 받을 원본 컬럼. None이면 RAW_FEATURES_V1(69개, 수성 raw run과 같은 순서).
    """

    PREPROCESS_ID = "raw"

    def __init__(self, input_columns: Sequence[str] | None = None):
        self.input_columns = input_columns

    # ---- 학습 ----
    def fit(self, X: pd.DataFrame, y=None):
        cols = list(self.input_columns or RAW_FEATURES_V1)
        leaked = sorted(set(cols) & META_COLUMNS)
        if leaked:
            raise ValueError(f"메타 컬럼은 모델 입력에 쓸 수 없습니다(누수): {leaked}")
        self._require(X, cols)
        self.input_columns_ = cols
        self.dropped_columns_ = [c for c in X.columns if c not in set(cols)]
        self.feature_names_ = list(cols)
        return self

    # ---- 변환 (학습·검증·서비스 공통) ----
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        self._require(X, self.input_columns_)
        return self._base(X)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_names_, dtype=object)

    # ---- 명세 (IO_SCHEMA ②-1) ----
    def manifest(self) -> dict:
        return {
            "preprocess_id": self.PREPROCESS_ID,
            "raw_schema": "raw-v1",
            "label_map": "label-v1",
            "classes": list(CLASSES),
            "input_columns": list(self.input_columns_),   # 서비스가 넘길 원본 컬럼
            "dropped_columns": list(self.dropped_columns_),
            "features": list(self.feature_names_),         # 모델 입력 특성 (변환 후, 순서 고정)
            "transforms": self._transforms_spec(),
            "params": self.get_params(),
        }

    # ---- 내부 ----
    @staticmethod
    def _require(X: pd.DataFrame, cols: Sequence[str]) -> None:
        missing = [c for c in cols if c not in X.columns]
        if missing:
            raise KeyError(f"MISSING_FEATURE: {missing[:10]}")

    def _base(self, X: pd.DataFrame) -> pd.DataFrame:
        base = X[self.input_columns_].apply(pd.to_numeric, errors="coerce")
        return base.replace([np.inf, -np.inf], np.nan).astype("float32")

    def _transforms_spec(self) -> list[dict]:
        return [{"type": "replace_inf", "value": "nan", "note": "결측 대체 없음 (모델이 결측 처리)"}]


class DirectionPreprocessor(RawPreprocessor):
    """후보: 기준선과 같은 원본 특성 + 방향 비대칭 파생 특성 5개 (direction.py 참고)."""

    PREPROCESS_ID = "myeonghyun_direction"

    def fit(self, X: pd.DataFrame, y=None):
        super().fit(X, y)
        missing = [c for c in DIRECTION_INPUTS if c not in self.input_columns_]
        if missing:
            raise ValueError(f"파생 특성에 필요한 원본 컬럼이 입력 목록에 없습니다: {missing}")
        self.feature_names_ = list(self.input_columns_) + list(DIRECTION_FEATURES)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        self._require(X, self.input_columns_)
        derived = add_direction_features(X).astype("float32")
        return pd.concat([self._base(X), derived], axis=1)[self.feature_names_]

    def _transforms_spec(self) -> list[dict]:
        return super()._transforms_spec() + [{
            "type": "derive_direction",
            "module": "nefty_prep.direction",
            "outputs": list(DIRECTION_FEATURES),
            "inputs": list(DIRECTION_INPUTS),
            "fitted_on": "none (행 단위 계산, 학습 값 없음)",
            "undefined": "nan",
        }]


REGISTRY = {
    RawPreprocessor.PREPROCESS_ID: RawPreprocessor,
    DirectionPreprocessor.PREPROCESS_ID: DirectionPreprocessor,
}


def get_preprocessor(preprocess_id: str, **params):
    if preprocess_id not in REGISTRY:
        raise KeyError(f"등록되지 않은 전처리: {preprocess_id}. 사용 가능: {list(REGISTRY)}")
    return REGISTRY[preprocess_id](**params)
