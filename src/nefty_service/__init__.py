"""Nefty 서비스 입력 계층: Flow CSV 입력 검증과 재생 (IO_SCHEMA ①, PROJECT_PLAN §8.2).

- `schema.RawSchema`  : 어떤 컬럼을 특성·메타·순서·그룹으로 볼지 정의
- `validate`          : CSV 파일 전체 검증 리포트, 레코드 1건 검증
- `replay.FlowReplayer`: CSV를 한 건씩 `record_id`·`seq`를 붙여 내보내는 입력 시뮬레이터

표준 라이브러리만 사용한다. import만으로 파일을 읽거나 재생하지 않는다.
"""

from .schema import FEATURE_SPEC_GUIDE, LABELS, MERGED_META_COLUMNS, RawSchema, load_manifest, to_label
from .validate import (
    INVALID_VALUE,
    MISSING_FEATURE,
    RecordError,
    ValidationReport,
    validate_flow_csv,
    validate_record,
)
from .replay import FeatureSpecError, FlowReplayer, ReplayItem, ReplayStats

__all__ = [
    "FEATURE_SPEC_GUIDE",
    "load_manifest",
    "FeatureSpecError",
    "LABELS",
    "MERGED_META_COLUMNS",
    "RawSchema",
    "to_label",
    "INVALID_VALUE",
    "MISSING_FEATURE",
    "RecordError",
    "ValidationReport",
    "validate_flow_csv",
    "validate_record",
    "FlowReplayer",
    "ReplayItem",
    "ReplayStats",
]

__version__ = "0.1.0"
