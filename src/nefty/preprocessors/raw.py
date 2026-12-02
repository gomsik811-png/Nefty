"""무가공 전처리: 메타·비숫자 컬럼만 빼고 원본 숫자 컬럼을 그대로 모델에 넣는다.

결측·inf 대체, 스케일링, 특성 선택을 하지 않는다 (LightGBM은 결측을 자체 처리).
기준선(Baseline) 비교용이다.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..preprocess import NeftyPreprocessor


class RawPreprocessor(NeftyPreprocessor):
    PREPROCESS_ID = "raw"

    def _fit(self, X: pd.DataFrame, y=None):
        self.feature_names_ = list(X.columns)

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        # inf는 LightGBM 입력 오류를 막기 위해 결측으로만 바꾼다 (값 가공 아님).
        return X[self.feature_names_].replace([np.inf, -np.inf], np.nan).astype("float32")

    def _transforms_spec(self) -> list[dict]:
        return [{"type": "none", "note": "숫자 원본 컬럼 그대로 사용, inf만 결측 처리"}]
