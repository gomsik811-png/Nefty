"""Load the team LightGBM estimator and apply its recorded preprocessing."""

import csv
import io
import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from dataset import transform
from lightgbm import LGBMClassifier

LABEL_NAMES = {
    "Normal": "정상",
    "DDoS": "DDoS",
    "DoS": "DoS",
    "Reconnaissance": "정찰·스캔",
    "Mirai": "Mirai",
}
CLASS_NAMES = tuple(LABEL_NAMES.values())
SCORE_COLUMNS = [f"{name} 점수" for name in CLASS_NAMES]
TRUTH_COLUMNS = ("label_v1", "class_label", "true_category", "true_label")
TRUTH_NAMES = {name.casefold(): label for name, label in LABEL_NAMES.items()}
TRUTH_NAMES.update({"benign": "정상", "recon": "정찰·스캔"})
ENDPOINT_LABELS = {"src_ip": "출발지 IP", "dst_ip": "대상 IP", "target_server": "대상 서버"}
META_COLUMNS = ("replay_order", "timestamp", *TRUTH_COLUMNS, *ENDPOINT_LABELS)


@dataclass
class FlowModel:
    estimator: LGBMClassifier
    preprocess: dict
    run: dict

    @classmethod
    def load(cls, directory: Path):
        preprocess = json.loads((directory / "preprocess.json").read_text(encoding="utf-8"))
        run = json.loads((directory / "run_info.json").read_text(encoding="utf-8"))
        estimator = joblib.load(directory / "model.joblib")
        features = preprocess["features"]
        if (
            not isinstance(estimator, LGBMClassifier)
            or run["split_version"] != "split_v2"
            or preprocess["preprocess_id"] != "raw"
            or preprocess["classes"] != list(LABEL_NAMES)
            or estimator.classes_.tolist() != list(range(len(LABEL_NAMES)))
            or len(features) != 69
            or estimator.feature_name_ != features
            or set(features).intersection(META_COLUMNS)
        ):
            raise ValueError("모델 파일과 전처리 명세의 클래스 또는 입력 컬럼이 일치하지 않아요.")
        return cls(estimator, preprocess, run)

    @property
    def features(self):
        return self.preprocess["features"]

    def predict(self, batch: pd.DataFrame, *, inference_ms: list[float] | None = None) -> pd.DataFrame:
        batch = batch.reset_index(drop=True)
        model_input = transform(batch, self.preprocess)
        started = perf_counter()
        probabilities = self.estimator.predict_proba(
            model_input, validate_features=True, num_threads=2
        )
        if inference_ms is not None:
            inference_ms.append((perf_counter() - started) * 1000)
        scores = pd.DataFrame(probabilities, columns=CLASS_NAMES)
        metadata = [name for name in ENDPOINT_LABELS if name in batch]
        result = batch.loc[:, ["replay_order", "timestamp", "Duration", "Number", "실제 유형", *metadata]].copy()
        result["분석 시각"] = pd.Series(
            pd.Timestamp.now(tz="Asia/Seoul").isoformat(timespec="seconds"), index=result.index
        )
        result["분석 방식"] = "LightGBM 실제 추론"
        result["예측 유형"] = scores.idxmax(axis=1)
        result["공격 점수"] = 1 - scores["정상"]
        return result.join(scores.set_axis(SCORE_COLUMNS, axis=1))


def read_header(source):
    if isinstance(source, Path):
        with source.open(encoding="utf-8-sig", newline="") as stream:
            return next(csv.reader(stream), [])

    source.seek(0)
    stream = io.TextIOWrapper(source, encoding="utf-8-sig", newline="")
    try:
        return next(csv.reader(stream), [])
    finally:
        stream.detach()
        source.seek(0)


def read_flows(source, features: list[str]) -> pd.DataFrame:
    header = read_header(source)
    if not header:
        raise ValueError("CSV의 첫 줄에 컬럼 이름이 필요해요.")
    missing = [name for name in features if name not in header]
    if missing:
        raise ValueError(f"필수 특성 {len(missing)}개 누락: {', '.join(missing[:8])}")
    if len(set(header)) != len(header):
        raise ValueError("CSV에 중복 컬럼 이름이 있어요.")

    allowed = set(features).union(META_COLUMNS)
    text_columns = {name: "string" for name in ("timestamp", *TRUTH_COLUMNS, *ENDPOINT_LABELS) if name in header}
    data = pd.read_csv(source, usecols=lambda name: name in allowed, dtype=text_columns, encoding="utf-8-sig")
    if data.empty:
        raise ValueError("CSV에 분석할 Flow가 없어요.")

    raw = data.loc[:, features]
    numeric = raw.apply(pd.to_numeric, errors="coerce")
    invalid = numeric.isna() & raw.notna()
    if invalid.any().any():
        columns = invalid.columns[invalid.any()].tolist()
        raise ValueError(f"숫자로 읽을 수 없는 특성 값이 있어요: {', '.join(columns[:8])}")
    data.loc[:, features] = numeric

    if "replay_order" not in data:
        data["replay_order"] = np.arange(1, len(data) + 1)
    order = pd.to_numeric(data["replay_order"], errors="coerce")
    values = order.to_numpy(dtype="float64", na_value=np.nan)
    if not np.isfinite(values).all() or (values < 1).any() or (values % 1 != 0).any():
        raise ValueError("재생 순번은 1 이상의 정수여야 해요.")
    if order.duplicated().any():
        raise ValueError("재생 순번이 중복됐어요.")
    data["replay_order"] = order

    if "timestamp" not in data:
        data["timestamp"] = pd.NA
    for name in ENDPOINT_LABELS:
        if name in data:
            data[name] = data[name].str.strip().replace("", pd.NA)
    truth_column = next((name for name in TRUTH_COLUMNS if name in data), None)
    data["실제 유형"] = (
        data[truth_column].str.strip().str.casefold().map(TRUTH_NAMES)
        if truth_column else pd.NA
    )
    return data.sort_values("replay_order").reset_index(drop=True)
