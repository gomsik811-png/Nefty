"""Flow CSV 재생 (입력 시뮬레이터, PROJECT_PLAN §8.2 "데이터 입력: 공개 데이터셋 기반 입력 및 재생").

CSV를 한 행씩 읽어 서비스 식별자(`record_id`, `seq`)를 붙이고, 지정한 속도로 내보낸다.

    from nefty_service import FlowReplayer, RawSchema, load_manifest

    schema = RawSchema.from_manifest(load_manifest("runs/<run_id>/manifest.json"),
                                     group_column="label", order_column="replay_order",
                                     time_column="collected_at")
    for item in FlowReplayer("service_sample.csv", schema, rate=50):
        if item.ok:
            outputs = predict([item.model_input])  # IO_SCHEMA ② predict(raw_records)
        else:
            log_error(item.to_dict())              # {"record_id", "seq", "error", "fields"}

- 모델 입력(`model_input`)은 `record_id` + 전처리 명세 `features`의 컬럼만, 명세 순서대로다.
  명세(feature_columns)가 없으면 FeatureSpecError로 설정 방법을 안내하고 재생하지 않는다.
- 실제 라벨·replay_order·수집 시각 등 나머지 컬럼은 `item.meta`에 원문으로 남아 재생·표시·평가에 쓴다.
- order_column이 있으면 그 기준으로 정렬해 재생한다(전체 행을 메모리에 올림, 같은 값은 파일 순서 유지).
  수집 시각은 정렬에 쓰지 않으므로 비어 있어도 replay_order 순서대로 재생된다.
  order_column이 없으면 파일 순서로 스트리밍한다.
- `schema.group_column`이 있으면 label-v1 대상이 아닌 행(Web-based 등)은 재생하지 않는다.
"""

from __future__ import annotations

import csv
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Iterator

from .schema import LABELS, RawSchema, to_label
from .validate import (
    RecordError,
    _check_header,
    is_missing,
    order_key,
    split_record,
    validate_record,
)

ON_INVALID = ("emit", "skip", "raise")


class ReplayError(ValueError):
    """재생을 시작할 수 없거나(on_invalid='raise'에서) 잘못된 레코드를 만났을 때."""


class FeatureSpecError(ReplayError):
    """모델 입력 특성 명세가 없거나 잘못돼 모델 입력을 만들 수 없을 때. 메시지에 설정 안내가 있다."""


@dataclass
class ReplayItem:
    """재생된 레코드 1건.

    features: 모델 입력 특성만 (float, 결측은 None). 메타 컬럼은 절대 들어가지 않는다.
    meta: 나머지 컬럼 원문 (실제 라벨, replay_order, 수집 시각 등). 모델에 넘기지 않는다.
    errors: 비어 있으면 모델에 넘겨도 되는 레코드.
    label: group_column으로 구한 label-v1 정답 (없으면 None). 대시보드 비교용이며 모델 입력이 아니다.
    """

    seq: int
    record_id: str
    features: dict
    meta: dict = field(default_factory=dict)
    errors: list[RecordError] = field(default_factory=list)
    label: str | None = None
    source_line: int = 0

    @property
    def ok(self) -> bool:
        return not self.errors

    @property
    def model_input(self) -> dict:
        """predict(raw_records)에 넘길 레코드: record_id + 명세 특성만, 명세 순서대로 (IO_SCHEMA ②).

        record_id는 모델 출력에 그대로 돌려받기 위한 식별자다. 특성이 아니다.
        """
        return {"record_id": self.record_id, **self.features}

    @property
    def feature_values(self) -> list:
        """명세 순서의 특성 값 목록 (배열 입력 모델용)."""
        return list(self.features.values())

    def to_dict(self) -> dict:
        """정상: {record_id, seq, input, meta}. 오류: IO_SCHEMA ② 오류 형식."""
        if self.ok:
            return {"record_id": self.record_id, "seq": self.seq,
                    "input": dict(self.features), "meta": dict(self.meta)}
        first = self.errors[0]
        out = {"record_id": self.record_id, "seq": self.seq, **first.to_dict()}
        if len(self.errors) > 1:
            out["details"] = [e.to_dict() for e in self.errors]
        return out


@dataclass
class ReplayStats:
    read: int = 0              # 파일에서 읽은 행 (start로 건너뛴 행 포함)
    skipped_start: int = 0     # start로 건너뛴 행
    filtered_out: int = 0      # label-v1 대상이 아니라 제외한 행
    replayed: int = 0          # seq를 받은 행 (정상 + 오류)
    invalid: int = 0           # 그중 검증 실패
    time_missing: int = 0      # 그중 수집 시각이 빈 행 (오류 아님)
    emitted: int = 0           # 실제로 내보낸 항목
    elapsed_s: float = 0.0

    @property
    def coverage(self) -> float:
        """재생 대상 중 정상 레코드 비율 (IO_SCHEMA ③-3 coverage의 입력 측)."""
        return (self.replayed - self.invalid) / self.replayed if self.replayed else 0.0

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["coverage"] = round(self.coverage, 6)
        return d


class FlowReplayer:
    """Flow CSV를 한 건씩 재생한다. 반복할 때마다 처음부터 다시 읽는다.

    Args:
        path: CSV 경로.
        schema: 컬럼 역할 (RawSchema). 모델 입력 특성 명세(feature_columns)가 반드시 있어야 한다.
            보통 `RawSchema.from_manifest(load_manifest(path), ...)`로 만든다. 없으면 FeatureSpecError.
        rate: 초당 내보낼 레코드 수. None이나 0이면 기다리지 않는다.
        start: 재생 순서 기준 앞에서 건너뛸 행 수 (필터 전 원본 행 기준).
        limit: 최대 재생 건수 (seq 기준, 오류 레코드 포함). None이면 끝까지.
        labels: 재생할 label-v1 클래스. None이면 5개 전부. group_column이 없으면 무시.
        sort: schema.order_column(replay_order 등) 기준 정렬 여부. None이면 order_column이 있을 때 정렬.
            수집 시각(time_column)은 정렬에 쓰지 않으므로 비어 있어도 순서에 영향이 없다.
        on_invalid: 'emit'(오류 항목도 내보냄) | 'skip'(건너뜀, seq는 소비) | 'raise'(ReplayError).
        id_prefix, id_width: record_id 형식 (기본 r-000001).
        clock, sleep: 시간 함수 (테스트에서 주입).
    """

    def __init__(self, path: str | Path, schema: RawSchema = RawSchema(), *, rate: float | None = None,
                 start: int = 0, limit: int | None = None, labels: Iterable[str] | None = None,
                 sort: bool | None = None, on_invalid: str = "emit", id_prefix: str = "r-",
                 id_width: int = 6, encoding: str = "utf-8-sig",
                 clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        problems = schema.spec_problems()
        if problems:
            raise FeatureSpecError("\n".join(problems))
        if sort is None:
            sort = bool(schema.order_column)
        if rate is not None and rate < 0:
            raise ValueError("rate는 0 이상이어야 합니다")
        if start < 0:
            raise ValueError("start는 0 이상이어야 합니다")
        if limit is not None and limit < 0:
            raise ValueError("limit는 0 이상이어야 합니다")
        if on_invalid not in ON_INVALID:
            raise ValueError(f"on_invalid는 {ON_INVALID} 중 하나여야 합니다")
        if sort and not schema.order_column:
            raise ValueError("sort=True에는 schema.order_column이 필요합니다")
        if labels is not None:
            resolved = []
            for name in labels:
                label = to_label(name)
                if label is None:
                    raise ValueError(f"label-v1에 없는 클래스입니다: {name!r} (가능: {LABELS})")
                resolved.append(label)
            labels = frozenset(resolved)

        self.path = Path(path)
        self.schema = schema
        self.rate = rate or None
        self.start = start
        self.limit = limit
        self.labels = labels
        self.sort = sort
        self.on_invalid = on_invalid
        self.id_prefix = id_prefix
        self.id_width = id_width
        self.encoding = encoding
        self._clock = clock
        self._sleep = sleep
        self.stats = ReplayStats()
        self.features: list[str] = []

    def make_record_id(self, seq: int) -> str:
        return f"{self.id_prefix}{seq:0{self.id_width}d}"

    # ---- 내부 ----
    def _rows(self) -> Iterator[tuple[int, dict]]:
        """(파일 행 번호, 행 dict)를 재생 순서대로 낸다. 헤더 검사도 여기서 한다."""
        if not self.path.is_file():
            raise ReplayError(f"파일이 없습니다: {self.path}")
        with self.path.open(newline="", encoding=self.encoding) as f:
            reader = csv.reader(f)
            header = next(reader, None)
            if header is None:
                raise ReplayError(f"빈 파일입니다 (헤더 없음): {self.path}")
            header = [h.strip() for h in header]
            problems = _check_header(header, self.schema)
            if problems:
                raise ReplayError("; ".join(problems))
            # 명세의 특성만, 명세 순서대로 (헤더 순서와 무관)
            self.features = list(self.schema.feature_columns)

            dict_reader = csv.DictReader(f, fieldnames=header)
            if not self.sort:
                for row in dict_reader:
                    yield reader.line_num + dict_reader.line_num, row
                return
            rows = [(reader.line_num + dict_reader.line_num, row) for row in dict_reader]
        col = self.schema.order_column
        rows.sort(key=lambda lr: order_key(lr[1].get(col)))
        yield from rows

    def _wait_for(self, index: int, t0: float) -> None:
        """index번째(0부터) 항목의 예정 시각 t0 + index/rate까지 기다린다."""
        if not self.rate:
            return
        delay = t0 + index / self.rate - self._clock()
        if delay > 0:
            self._sleep(delay)

    def __iter__(self) -> Iterator[ReplayItem]:
        stats = self.stats = ReplayStats()
        t0 = self._clock()
        group_col = self.schema.group_column
        time_col = self.schema.time_column
        wanted = self.labels if self.labels is not None else frozenset(LABELS)
        try:
            for line, row in self._rows():
                if self.limit is not None and stats.replayed >= self.limit:
                    break
                stats.read += 1
                if stats.read <= self.start:
                    stats.skipped_start += 1
                    continue
                label = to_label(row.get(group_col)) if group_col else None
                if group_col and label not in wanted:
                    stats.filtered_out += 1
                    continue

                stats.replayed += 1
                seq = stats.replayed
                record_id = self.make_record_id(seq)
                errors = validate_record(row, self.features, self.schema)
                features, meta = split_record(row, self.features)
                if time_col and is_missing(meta.get(time_col)):
                    stats.time_missing += 1  # 수집 시각이 비어도 재생한다 (메타일 뿐)
                item = ReplayItem(seq=seq, record_id=record_id, features=features, meta=meta,
                                  errors=errors, label=label, source_line=line)
                if errors:
                    stats.invalid += 1
                    if self.on_invalid == "raise":
                        raise ReplayError(f"{line}행 검증 실패: {item.to_dict()}")
                    if self.on_invalid == "skip":
                        continue

                self._wait_for(stats.emitted, t0)
                stats.emitted += 1
                yield item
        finally:
            stats.elapsed_s = round(self._clock() - t0, 6)

    def records(self) -> Iterator[dict]:
        """정상 레코드의 모델 입력(record_id + 특성)만 낸다. 오류 레코드는 건너뛴다."""
        for item in self:
            if item.ok:
                yield item.model_input

    def batches(self, size: int) -> Iterator[list[ReplayItem]]:
        """size건씩 묶어서 낸다 (predict(raw_records) 배치 호출용)."""
        if size <= 0:
            raise ValueError("size는 1 이상이어야 합니다")
        batch: list[ReplayItem] = []
        for item in self:
            batch.append(item)
            if len(batch) == size:
                yield batch
                batch = []
        if batch:
            yield batch
