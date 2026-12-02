"""Flow CSV 입력 검증 (PROJECT_PLAN §8.2 "데이터 처리: 입력 유효성 검증").

두 단계로 나눈다.
- 파일 검증 `validate_flow_csv`: 재생 전에 파일 전체를 훑어 헤더·행 단위 문제를 리포트로 모은다.
- 레코드 검증 `validate_record`: 재생/추론 직전 1건을 검사해 IO_SCHEMA ② 오류 코드를 돌려준다.

오류 코드 (IO_SCHEMA ②):
- MISSING_FEATURE: 특성 컬럼이 없거나 값이 비어 있음(빈칸, NaN, null 등)
- INVALID_VALUE  : 특성 값이 숫자가 아니거나 inf, 또는 행의 필드 수가 헤더보다 많음
"""

from __future__ import annotations

import csv
import math
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

from .schema import FEATURE_SPEC_GUIDE, RawSchema, to_label

MISSING_FEATURE = "MISSING_FEATURE"
INVALID_VALUE = "INVALID_VALUE"

# csv.DictReader가 헤더보다 많은 필드를 담는 키
EXTRA_FIELDS_KEY = None
EXTRA_FIELDS_NAME = "<extra_fields>"

MISSING_TOKENS = frozenset({"", "nan", "na", "n/a", "null", "none"})


@dataclass(frozen=True)
class RecordError:
    code: str
    fields: tuple[str, ...]

    def to_dict(self) -> dict:
        return {"error": self.code, "fields": list(self.fields)}


def is_missing(value: object) -> bool:
    if value is None:
        return True
    if isinstance(value, float):
        return math.isnan(value)
    if isinstance(value, str):
        return value.strip().lower() in MISSING_TOKENS
    return False


def parse_number(value: object) -> float:
    """숫자로 해석한다. 실패하면 ValueError. 결측은 호출 전에 `is_missing`으로 거른다."""
    if isinstance(value, bool):
        raise ValueError(f"bool은 숫자 특성으로 받지 않습니다: {value!r}")
    if isinstance(value, (int, float)):
        return float(value)
    return float(str(value).strip())


def validate_record(record: Mapping, features: Sequence[str], schema: RawSchema = RawSchema()) -> list[RecordError]:
    """레코드 1건 검사. 문제가 없으면 빈 리스트. MISSING_FEATURE가 있으면 먼저 온다."""
    missing: list[str] = []
    invalid: list[str] = []
    for col in features:
        if col not in record:
            missing.append(col)
            continue
        value = record[col]
        if is_missing(value):
            if not schema.allow_missing:
                missing.append(col)
            continue
        try:
            number = parse_number(value)
        except (TypeError, ValueError):
            invalid.append(col)
            continue
        if math.isinf(number) and not schema.allow_inf:
            invalid.append(col)
    if record.get(EXTRA_FIELDS_KEY):
        invalid.append(EXTRA_FIELDS_NAME)

    errors = []
    if missing:
        errors.append(RecordError(MISSING_FEATURE, tuple(missing)))
    if invalid:
        errors.append(RecordError(INVALID_VALUE, tuple(invalid)))
    return errors


def split_record(record: Mapping, features: Sequence[str]) -> tuple[dict, dict]:
    """행을 (모델 입력 특성, 메타)로 나눈다.

    - 특성: `features` 컬럼만, 지정 순서대로. 값은 float(결측은 None), 해석 실패 시 원문 유지.
      값 자체를 가공하지 않고 문자열 → 숫자 해석만 한다 (IO_SCHEMA ① "변환하지 않고 그대로 전달").
    - 메타: 나머지 컬럼 원문 (라벨·순서·수집 시각 등). 모델에 넘기지 않는다.
    """
    feats: dict = {}
    for col in features:
        value = record.get(col)
        if is_missing(value):
            feats[col] = None
            continue
        try:
            feats[col] = parse_number(value)
        except (TypeError, ValueError):
            feats[col] = value  # 검증 실패 레코드는 원문 유지
    wanted = set(features)
    meta = {k: v for k, v in record.items() if k is not EXTRA_FIELDS_KEY and k not in wanted}
    return feats, meta


@dataclass
class ValidationReport:
    """파일 검증 결과. `ok`가 False면 `file_errors` 또는 행 오류가 있다."""

    path: str
    file_errors: list[str] = field(default_factory=list)
    header: list[str] = field(default_factory=list)
    feature_columns: list[str] = field(default_factory=list)
    feature_spec: bool = False  # False면 feature_columns는 이름으로 추정한 '후보'이고 모델 입력은 못 만든다
    notices: list[str] = field(default_factory=list)
    excluded_columns: list[str] = field(default_factory=list)
    rows: int = 0
    valid_rows: int = 0
    error_counts: dict[str, int] = field(default_factory=dict)
    column_errors: dict[str, dict[str, int]] = field(default_factory=dict)
    samples: list[dict] = field(default_factory=list)
    label_counts: dict[str, int] = field(default_factory=dict)
    order_unparsed: int = 0
    order_descending: int = 0
    time_missing: int = 0
    truncated: bool = False

    @property
    def invalid_rows(self) -> int:
        return self.rows - self.valid_rows

    @property
    def ok(self) -> bool:
        return not self.file_errors and self.invalid_rows == 0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["ok"] = self.ok
        d["invalid_rows"] = self.invalid_rows
        return d

    def summary(self) -> str:
        lines = [f"파일: {self.path}", f"결과: {'통과' if self.ok else '실패'}"]
        lines += [f"  [파일 오류] {e}" for e in self.file_errors]
        if self.header:
            if self.feature_spec:
                lines.append(f"컬럼 {len(self.header)}개, 모델 입력 특성 {len(self.feature_columns)}개 (명세 순서): "
                             + ", ".join(self.feature_columns))
            else:
                lines.append(f"컬럼 {len(self.header)}개, 특성 후보 {len(self.feature_columns)}개 (명세 없음 → 이름으로 추정)")
            if self.excluded_columns:
                lines.append(f"모델 입력에서 제외(메타 등): {', '.join(self.excluded_columns)}")
            lines.append(f"행 {self.rows:,}개: 정상 {self.valid_rows:,} / 오류 {self.invalid_rows:,}"
                         + (" (max_rows에서 중단)" if self.truncated else ""))
        for code, n in sorted(self.error_counts.items()):
            lines.append(f"  {code}: {n:,}행")
        worst = sorted(self.column_errors.items(), key=lambda kv: -sum(kv[1].values()))[:10]
        for col, counts in worst:
            detail = ", ".join(f"{c} {n:,}" for c, n in sorted(counts.items()))
            lines.append(f"    - {col}: {detail}")
        if self.label_counts:
            labels = ", ".join(f"{k} {v:,}" for k, v in sorted(self.label_counts.items()))
            lines.append(f"label-v1 분포: {labels}")
        if self.order_unparsed:
            lines.append(f"순서 컬럼 해석 불가: {self.order_unparsed:,}행")
        if self.order_descending:
            lines.append(f"순서 컬럼이 앞 행보다 작아지는 곳: {self.order_descending:,}곳 (재생 시 이 컬럼 기준으로 자동 정렬)")
        if self.time_missing:
            lines.append(f"수집 시각 빈 행: {self.time_missing:,}행 (오류 아님, 재생 가능)")
        for s in self.samples[:5]:
            lines.append(f"  예) {s['line']}행 {s['error']}: {', '.join(s['fields'][:5])}")
        lines += [f"[안내] {n}" for n in self.notices]
        return "\n".join(lines)


def order_key(value: object) -> tuple:
    """순서 컬럼 정렬 키: 숫자 → ISO 날짜시각 → 문자열 → 결측 순. 같은 종류끼리 비교된다."""
    if is_missing(value):
        return (3, 0.0, "")
    text = str(value).strip()
    try:
        return (0, float(text), "")
    except ValueError:
        pass
    from datetime import datetime

    try:
        return (1, datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp(), "")
    except ValueError:
        return (2, 0.0, text)


def _check_header(header: list[str], schema: RawSchema) -> list[str]:
    errors = []
    dup = [c for c, n in Counter(header).items() if n > 1]
    if dup:
        errors.append(f"중복 컬럼: {dup}")
    blank = [i for i, c in enumerate(header) if not c.strip()]
    if blank:
        errors.append(f"이름 없는 컬럼 위치: {blank}")
    missing = [c for c in schema.required_columns() if c not in header]
    if missing:
        errors.append(f"{MISSING_FEATURE}: 필수 컬럼 없음 {missing}")
    if schema.has_feature_spec:
        errors += schema.spec_problems()
    return errors


def validate_flow_csv(path: str | Path, schema: RawSchema = RawSchema(), *, max_rows: int | None = None,
                      sample_limit: int = 20, encoding: str = "utf-8-sig") -> ValidationReport:
    """Flow CSV 파일 전체를 스트리밍으로 검증한다 (메모리에 전부 올리지 않음).

    Args:
        path: CSV 경로.
        schema: 컬럼 역할. 기본값은 "모든 컬럼이 숫자 특성".
        max_rows: 앞에서부터 이 행 수까지만 검사 (큰 파일 빠른 확인용).
        sample_limit: 리포트에 남길 오류 예시 개수.
        encoding: 기본 utf-8-sig (BOM 허용).

    Returns:
        ValidationReport. 파일을 열 수 없거나 헤더가 잘못되면 `file_errors`에 담고 행 검사는 하지 않는다.
    """
    path = Path(path)
    report = ValidationReport(path=str(path))
    if not path.is_file():
        report.file_errors.append(f"파일이 없습니다: {path}")
        return report

    error_counts: Counter = Counter()
    column_errors: dict[str, Counter] = defaultdict(Counter)
    label_counts: Counter = Counter()
    prev_order: tuple | None = None

    try:
        with path.open(newline="", encoding=encoding) as f:
            reader = csv.reader(f)
            header = next(reader, None)
            if header is None:
                report.file_errors.append("빈 파일입니다 (헤더 없음)")
                return report
            header = [h.strip() for h in header]
            report.header = header
            report.file_errors += _check_header(header, schema)
            if report.file_errors:
                return report
            features = schema.resolve_features(header)
            report.feature_columns = features
            report.feature_spec = schema.has_feature_spec
            if not schema.has_feature_spec:
                report.notices.append(FEATURE_SPEC_GUIDE)
            report.excluded_columns = schema.excluded_columns(header)
            if not features:
                report.file_errors.append("특성 컬럼이 없습니다 (모든 컬럼이 메타로 지정됨)")
                return report

            dict_reader = csv.DictReader(f, fieldnames=header)
            for record in dict_reader:
                if max_rows is not None and report.rows >= max_rows:
                    report.truncated = True
                    break
                report.rows += 1
                line = reader.line_num + dict_reader.line_num  # 파일 기준 행 번호 (헤더 = 1행)
                errors = validate_record(record, features, schema)
                if errors:
                    for err in errors:
                        error_counts[err.code] += 1
                        for col in err.fields:
                            column_errors[col][err.code] += 1
                    if len(report.samples) < sample_limit:
                        report.samples.append({"line": line, "error": errors[0].code,
                                               "fields": list(errors[0].fields)})
                else:
                    report.valid_rows += 1

                if schema.time_column and is_missing(record.get(schema.time_column)):
                    report.time_missing += 1
                if schema.group_column:
                    label_counts[to_label(record.get(schema.group_column)) or "(제외)"] += 1
                if schema.order_column:
                    key = order_key(record.get(schema.order_column))
                    if key[0] >= 2:
                        report.order_unparsed += 1
                    elif prev_order is not None and key < prev_order:
                        report.order_descending += 1
                    if key[0] < 2:
                        prev_order = key
    except UnicodeDecodeError as e:
        report.file_errors.append(f"인코딩 오류({encoding}): {e}")
    except csv.Error as e:
        report.file_errors.append(f"CSV 형식 오류: {e}")

    report.error_counts = dict(error_counts)
    report.column_errors = {c: dict(v) for c, v in column_errors.items()}
    report.label_counts = dict(label_counts)
    return report
