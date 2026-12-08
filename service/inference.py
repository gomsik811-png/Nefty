"""Load the team LightGBM estimator and apply its recorded preprocessing."""

import csv
import io
import json
import sys
from dataclasses import dataclass
from os import getenv
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

SERVICE_ROOT = Path(__file__).resolve().parent
REPOSITORY_ROOT = str(SERVICE_ROOT.parent)
if REPOSITORY_ROOT not in sys.path:
    sys.path.insert(0, REPOSITORY_ROOT)

from src.dataset import transform

LABEL_NAMES = {
    "Normal": "정상",
    "DDoS": "DDoS",
    "DoS": "DoS",
    "Reconnaissance": "정찰·스캔",
    "Mirai": "Mirai",
}
CLASS_NAMES = tuple(LABEL_NAMES.values())
SCORE_COLUMNS = [f"{name} 점수" for name in CLASS_NAMES]
INFERENCE_TIME_COLUMN = "추론 ms"
INFERENCE_TIME_KIND_COLUMN = "추론 시간 구분"
SINGLE_FLOW_TIMING = "단건 실측"
BATCH_AVERAGE_TIMING = "배치 건당 평균"
TRUTH_COLUMNS = ("label_v1", "class_label", "true_category", "true_label")
TRUTH_NAMES = {name.casefold(): label for name, label in LABEL_NAMES.items()}
TRUTH_NAMES.update({"benign": "정상", "recon": "정찰·스캔"})
ENDPOINT_LABELS = {"src_ip": "출발지 IP", "dst_ip": "대상 IP", "target_server": "대상 서버"}
META_COLUMNS = ("replay_order", "timestamp", *TRUTH_COLUMNS, *ENDPOINT_LABELS)


@dataclass(frozen=True)
class ModelProfile:
    split_version: str
    run_id: str
    model_directory: Path
    sample_path: Path


MODEL_PROFILES = {
    "split_v2": ModelProfile(
        "split_v2", "20261202-0746_승민_lgbm_raw", SERVICE_ROOT / "artifacts",
        SERVICE_ROOT / "split_v2_test_demo_sequence.csv",
    ),
    "split_v3": ModelProfile(
        "split_v3", "20261204-0753_현우_lgbm_raw", SERVICE_ROOT / "artifacts" / "split_v3",
        SERVICE_ROOT / "split_v3_test_replay_sample.csv",
    ),
}


def get_model_profile(default: str = "split_v2") -> ModelProfile:
    name = getenv("NEFTY_MODEL_PROFILE", default)
    if name not in MODEL_PROFILES:
        choices = ", ".join(MODEL_PROFILES)
        raise ValueError(f"NEFTY_MODEL_PROFILE은 {choices} 중 하나로 설정해 주세요. 현재 값: {name!r}")
    return MODEL_PROFILES[name]


@dataclass
class FlowModel:
    estimator: LGBMClassifier
    preprocess: dict
    run: dict

    @classmethod
    def load(cls, directory: Path, *, expected_run_id: str | None = None, expected_split: str = "split_v2"):
        run = json.loads((directory / "run_info.json").read_text(encoding="utf-8"))
        if not isinstance(run, dict):
            raise ValueError("모델 실행 정보의 형식을 확인해 주세요.")
        if expected_run_id is not None and run.get("run_id") != expected_run_id:
            found = run.get("run_id") or "기록 없음"
            raise ValueError(f"필요한 학습 결과는 {expected_run_id}이에요. 현재 학습 결과: {found}")
        if run.get("split_version") != expected_split:
            found = run.get("split_version") or "기록 없음"
            raise ValueError(f"필요한 데이터 분할은 {expected_split}이에요. 현재 데이터 분할: {found}")

        preprocess = json.loads((directory / "preprocess.json").read_text(encoding="utf-8"))
        if not isinstance(preprocess, dict):
            raise ValueError("모델 전처리 명세의 형식을 확인해 주세요.")
        features = preprocess.get("features")
        if (
            preprocess.get("preprocess_id") != "raw"
            or preprocess.get("classes") != list(LABEL_NAMES)
            or not isinstance(features, list)
            or len(features) != 69
            or not all(isinstance(feature, str) for feature in features)
            or len(set(features)) != len(features)
            or set(features).intersection(META_COLUMNS)
        ):
            raise ValueError("모델 전처리 명세가 raw · 69개 특성 · 5개 클래스 순서 조건과 일치하지 않아요.")

        estimator = joblib.load(directory / "model.joblib")
        if (
            not isinstance(estimator, LGBMClassifier)
            or estimator.classes_.tolist() != list(range(len(LABEL_NAMES)))
            or estimator.feature_name_ != features
        ):
            raise ValueError("모델 파일과 전처리 명세의 클래스 또는 입력 컬럼이 일치하지 않아요.")
        return cls(estimator, preprocess, run)

    @property
    def features(self):
        return self.preprocess["features"]

    def predict(self, batch: pd.DataFrame, *, inference_ms: list[float] | None = None) -> pd.DataFrame:
        """Predict a batch and optionally record full call time in milliseconds.

        Each accumulated value measures one successful call. For more than one
        Flow, each history entry displays the same amortized time, with its basis.
        """
        started = perf_counter()
        batch = batch.reset_index(drop=True)
        model_input = transform(batch, self.preprocess)
        probabilities = self.estimator.predict_proba(
            model_input, validate_features=True, num_threads=2
        )
        scores = pd.DataFrame(probabilities, columns=CLASS_NAMES)
        metadata = [name for name in ENDPOINT_LABELS if name in batch]
        result = batch.loc[:, ["replay_order", "timestamp", "Duration", "Number", "실제 유형", *metadata]].copy()
        result["분석 시각"] = pd.Series(
            pd.Timestamp.now(tz="Asia/Seoul").isoformat(timespec="seconds"), index=result.index
        )
        result["분석 방식"] = "LightGBM 실제 추론"
        result["예측 유형"] = scores.idxmax(axis=1)
        result["공격 점수"] = 1 - scores["정상"]
        result = result.join(scores.set_axis(SCORE_COLUMNS, axis=1))
        if inference_ms is not None:
            elapsed = (perf_counter() - started) * 1000
            result[INFERENCE_TIME_COLUMN] = elapsed / len(result)
            result[INFERENCE_TIME_KIND_COLUMN] = (
                SINGLE_FLOW_TIMING if len(result) == 1 else BATCH_AVERAGE_TIMING
            )
            inference_ms.append(elapsed)
        return result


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
