"""명현 전처리 후보: 방향 비대칭 파생 특성 (`myeonghyun_direction`).

- `columns`      : raw-v1 원본 특성 69개, 모델 입력 금지 메타 컬럼
- `direction`    : 파생 특성 계산 (순수 Python `derive_record`, pandas `add_direction_features`)
- `preprocessors`: sklearn Pipeline용 `RawPreprocessor`(기준선), `DirectionPreprocessor`(후보)
                   → pandas·scikit-learn 필요. 이 패키지 import만으로는 불러오지 않는다.

import만으로 데이터를 읽거나 학습하지 않는다.
"""

from .columns import ATTACKS, CLASSES, META_COLUMNS, RAW_FEATURES_V1
from .direction import DIRECTION_FEATURES, DIRECTION_INPUTS, derive_record

__all__ = [
    "ATTACKS",
    "CLASSES",
    "META_COLUMNS",
    "RAW_FEATURES_V1",
    "DIRECTION_FEATURES",
    "DIRECTION_INPUTS",
    "derive_record",
]
