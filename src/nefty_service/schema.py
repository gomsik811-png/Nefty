"""Raw 입력(raw-v1) 컬럼 역할 정의.

실제 컬럼명은 데이터 검토(D3) 후 확정된다(IO_SCHEMA §⑥). 그래서 컬럼명을 코드에 고정하지 않고
`RawSchema`로 받는다. 특성 컬럼을 지정하지 않으면 "메타·서비스 컬럼을 뺀 나머지 전부"를 특성으로 본다.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

# label-v1 : 클래스 순서 고정 (IO_SCHEMA ②)
LABELS: tuple[str, ...] = ("Normal", "DDoS", "DoS", "Reconnaissance", "Mirai")

# 원본 공격 그룹/정상 유형 문자열 → label-v1. 비교는 소문자·공백/`_`/`-` 제거 후 한다.
# 위에 없는 그룹(Web-based, Brute Force, Spoofing 등)은 재생에서 제외한다.
GROUP_TO_LABEL: dict[str, str] = {
    "benign": "Normal",
    "normal": "Normal",
    "sensor": "Normal",
    "ssh": "Normal",
    "grafana": "Normal",
    "ddos": "DDoS",
    "dos": "DoS",
    "reconnaissance": "Reconnaissance",
    "recon": "Reconnaissance",
    "mirai": "Mirai",
}

# 팀 통합 CSV(ids_original_merged.csv)가 앞에 붙이는 메타 컬럼. 특성으로 쓰면 누수다.
MERGED_META_COLUMNS: tuple[str, ...] = ("row_id", "attack_group", "attack_type", "source_file", "label_v1")

# 서비스가 재생 시 붙이는 컬럼 (IO_SCHEMA ① "서비스 부여")
SERVICE_COLUMNS: tuple[str, ...] = ("record_id", "seq")

# 특성을 자동으로 고를 때(feature_columns 미지정) 이름만 보고 메타로 빼는 컬럼.
# 비교는 소문자·공백/`_`/`-` 제거 후 한다 ("Replay Order" == "replay_order").
# - 식별·순서·정답 컬럼: 특성 목록에 명시적으로 넣어도 누수로 보고 거부한다.
IDENTITY_META_NAMES: frozenset[str] = frozenset({
    "replayorder", "재생순서", "recordid", "seq", "rowid", "flowid", "sourcefile",
    "label", "labelv1", "truelabel", "라벨", "실제라벨", "정답",
    "attack", "attacklabel", "attackgroup", "attacktype", "attackcategory", "class", "category",
    "srcip", "dstip", "sourceip", "destinationip", "srcport", "dstport", "sourceport", "destinationport",
})
# - 시각 컬럼: 자동 선택에서만 뺀다 (특성으로 쓰려면 feature_columns에 명시).
TIME_META_NAMES: frozenset[str] = frozenset({
    "timestamp", "time", "datetime", "date", "collectedat", "collectiontime", "collecttime",
    "capturetime", "capturedat", "observedat", "starttime", "endtime", "flowstart", "flowend",
    "수집시각", "수집시간", "관측시각",
})


def _norm(text: str) -> str:
    return re.sub(r"[\s_\-]+", "", str(text).strip().lower())


FEATURE_SPEC_GUIDE = """모델 입력 특성 명세가 없습니다. 모델 입력을 만들기 전에 다음 중 하나를 지정하세요.
  1) 팀 전처리 명세: --manifest <run 폴더>/manifest.json
     (Drive '05. 모델링 저장/runs/<run_id>/manifest.json'의 "features" 목록 순서대로 모델에 전달)
  2) 특성 목록 직접 지정: --features 컬럼1,컬럼2,...  (명세의 features와 같은 순서)
  Python: RawSchema.from_manifest(load_manifest(path), group_column="label",
                                  order_column="replay_order", time_column="collected_at")
  실제 라벨·replay_order·수집 시각은 --group-col / --order-col / --time-col로 지정하면 메타로 남습니다."""


def load_manifest(path) -> dict:
    """manifest.json을 읽는다 (JSON만 지원)."""
    import json
    from pathlib import Path

    return json.loads(Path(path).read_text(encoding="utf-8"))


def is_default_meta(column: str) -> bool:
    key = _norm(column)
    return key in IDENTITY_META_NAMES or key in TIME_META_NAMES


_LABEL_BY_NORM = {_norm(label): label for label in LABELS}


def to_label(group: object) -> str | None:
    """그룹 문자열(또는 이미 label-v1 이름)을 label-v1로 바꾼다. 대상이 아니면 None."""
    if group is None:
        return None
    key = _norm(group)
    if not key:
        return None
    return _LABEL_BY_NORM.get(key) or GROUP_TO_LABEL.get(key)


@dataclass(frozen=True)
class RawSchema:
    """CSV 컬럼 역할.

    Args:
        feature_columns: 모델 입력 특성 컬럼(숫자여야 함). 비우면 헤더에서 메타 컬럼을 뺀 나머지 전부를
            특성으로 본다. 지정하면 CSV에 모두 있어야 하고, 메타 역할 컬럼이 섞이면 누수로 거부한다.
        meta_columns: 특성으로 쓰지 않는 컬럼(IP, 포트, Flow ID 등). 숫자·결측 검사 대상이 아니다.
        order_column: 재생 순서 컬럼(replay_order 등). 특성에서 빠진다. 없으면 파일 순서로 재생한다.
        group_column: 실제 라벨/공격 그룹 컬럼. 특성에서 빠지고, label-v1 대상이 아닌 행은 재생에서 제외한다.
        time_column: 수집 시각 컬럼. 특성에서 빠지고, 비어 있어도 오류가 아니다(대시보드 표시용).
        auto_meta: True면 특성 자동 선택 시 이름이 메타처럼 보이는 컬럼(replay_order, label, timestamp,
            수집시각 등 `IDENTITY_META_NAMES`·`TIME_META_NAMES`)도 뺀다.
        allow_missing: True면 특성의 빈 값·NaN을 오류로 보지 않는다(값은 None으로 전달).
        allow_inf: True면 inf/-inf를 오류로 보지 않는다.
    """

    feature_columns: tuple[str, ...] = ()
    meta_columns: tuple[str, ...] = ()
    order_column: str | None = None
    group_column: str | None = None
    time_column: str | None = None
    auto_meta: bool = True
    allow_missing: bool = False
    allow_inf: bool = False

    def __post_init__(self) -> None:
        # list로 넘겨도 동작하도록 tuple로 맞춘다 (frozen이므로 object.__setattr__ 사용)
        object.__setattr__(self, "feature_columns", tuple(self.feature_columns))
        object.__setattr__(self, "meta_columns", tuple(self.meta_columns))

    @property
    def role_columns(self) -> list[str]:
        """순서·라벨·시각 컬럼 (지정된 것만)."""
        return [c for c in (self.order_column, self.group_column, self.time_column) if c]

    @property
    def non_feature_columns(self) -> set[str]:
        return set(self.meta_columns) | set(SERVICE_COLUMNS) | set(self.role_columns)

    def is_meta(self, column: str) -> bool:
        return column in self.non_feature_columns or (self.auto_meta and is_default_meta(column))

    def resolve_features(self, header: Sequence[str]) -> list[str]:
        """헤더 기준 모델 입력 특성 컬럼 목록 (지정 순서 유지)."""
        if self.feature_columns:
            return list(self.feature_columns)
        return [c for c in header if not self.is_meta(c)]

    def excluded_columns(self, header: Sequence[str]) -> list[str]:
        """헤더 중 모델 입력에서 빠지는 컬럼 (메타로 전달)."""
        features = set(self.resolve_features(header))
        return [c for c in header if c not in features]

    def leaked_features(self) -> list[str]:
        """명시한 특성 중 메타 역할(지정 메타·순서·라벨·시각·서비스·식별 이름) 컬럼. 비어 있어야 정상."""
        return [c for c in self.feature_columns
                if c in self.non_feature_columns or _norm(c) in IDENTITY_META_NAMES]

    def required_columns(self) -> list[str]:
        """CSV 헤더에 반드시 있어야 하는 컬럼."""
        cols = list(self.feature_columns)
        for c in self.role_columns:
            if c not in cols:
                cols.append(c)
        return cols

    @property
    def has_feature_spec(self) -> bool:
        """모델 입력 특성 목록이 명시돼 있는지 (전처리 명세 또는 직접 지정)."""
        return bool(self.feature_columns)

    def spec_problems(self) -> list[str]:
        """특성 명세 자체의 문제 (없음·중복·메타 누수). 비어 있어야 모델 입력을 만들 수 있다."""
        if not self.feature_columns:
            return [FEATURE_SPEC_GUIDE]
        problems = []
        dup = [c for c, n in Counter(self.feature_columns).items() if n > 1]
        if dup:
            problems.append(f"특성 명세에 중복 컬럼: {dup}")
        leaked = self.leaked_features()
        if leaked:
            problems.append(f"메타 컬럼이 모델 입력 특성에 포함됨(누수): {leaked}")
        return problems

    @classmethod
    def from_manifest(cls, manifest: Mapping, **overrides) -> "RawSchema":
        """전처리 명세(IO_SCHEMA ②-1, manifest.json)에서 스키마를 만든다.

        `features` → 특성 컬럼(명세 순서 그대로 모델 입력 순서), `dropped_columns` → 메타 컬럼.
        순서·라벨·시각 컬럼 등 나머지 인자는 overrides로 준다.
        `features`가 없거나 문자열 목록이 아니면 ValueError (설정 안내 포함).
        """
        features = manifest.get("features")
        if (not isinstance(features, (list, tuple)) or not features
                or not all(isinstance(c, str) and c.strip() for c in features)):
            raise ValueError("전처리 명세에 'features'(특성 컬럼명 목록)가 없거나 형식이 잘못됐습니다.\n"
                             + FEATURE_SPEC_GUIDE)
        dropped = [c for c in (manifest.get("dropped_columns") or ()) if c not in features]
        kwargs = {"feature_columns": tuple(features), "meta_columns": tuple(dropped)}
        kwargs.update(overrides)
        return cls(**kwargs)

    @classmethod
    def for_merged_csv(cls, feature_columns: Iterable[str] = (), meta_columns: Iterable[str] = (),
                       **overrides) -> "RawSchema":
        """팀 통합 CSV용 기본값: 추가 메타 컬럼 제외, `label_v1`을 그룹 컬럼으로 사용."""
        kwargs = {
            "feature_columns": tuple(feature_columns),
            "meta_columns": tuple(dict.fromkeys([*MERGED_META_COLUMNS, *meta_columns])),
            "group_column": "label_v1",
        }
        kwargs.update(overrides)
        return cls(**kwargs)
