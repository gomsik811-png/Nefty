"""실행 결과 묶음 저장/로드와 서비스용 predict (IO_SCHEMA ②)."""

from __future__ import annotations

import json
import platform
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import config


def make_run_id(member: str, model_name: str, preprocess_id: str) -> str:
    return f"{datetime.now():%Y%m%d-%H%M}_{member}_{model_name}_{preprocess_id}"


def library_versions() -> dict:
    import sklearn
    vers = {"python": platform.python_version(), "pandas": pd.__version__,
            "numpy": np.__version__, "scikit-learn": sklearn.__version__}
    try:
        import lightgbm
        vers["lightgbm"] = lightgbm.__version__
    except ImportError:
        pass
    return vers


def save_run(runs_dir: str | Path, run_id: str, pipeline, manifest: dict,
             metrics: dict, run_info: dict) -> Path:
    """Drive `05. 모델링 저장/runs/<run_id>/`에 결과 묶음을 저장한다. 기존 run은 덮어쓰지 않는다."""
    run_dir = Path(runs_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    joblib.dump(pipeline, run_dir / "model.joblib")
    for name, obj in (("manifest", manifest), ("metrics", metrics), ("run_info", run_info)):
        (run_dir / f"{name}.json").write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str),
                                              encoding="utf-8")
    return run_dir


def load_runs_table(runs_dir: str | Path, split: str = "valid") -> pd.DataFrame:
    """runs 폴더의 metrics.json을 모아 비교표를 만든다."""
    rows = []
    for d in sorted(Path(runs_dir).glob("*/metrics.json")):
        m = json.loads(d.read_text(encoding="utf-8")).get(split, {})
        if m:
            rows.append({"run_id": d.parent.name, "macro_f1": m.get("macro_f1"),
                         "normal_fpr": m.get("normal_fpr"), "attack_recall": m.get("attack_recall_binary"),
                         "accuracy": m.get("accuracy")})
    return pd.DataFrame(rows)


def predict(pipeline, raw_records: list[dict], model_version: str) -> list[dict]:
    """서비스용 추론: 원본 레코드 목록 → 모델 출력 스키마 v1 목록."""
    df = pd.DataFrame(raw_records)
    t0 = time.perf_counter()
    proba = pipeline.predict_proba(df)
    per_ms = (time.perf_counter() - t0) * 1000 / max(len(df), 1)
    out = []
    for i, p in enumerate(proba):
        out.append({
            "record_id": raw_records[i].get("record_id"),
            "predicted_label": config.CLASSES[int(np.argmax(p))],
            "probabilities": {c: float(v) for c, v in zip(config.CLASSES, p)},
            "model_version": model_version,
            "inference_ms": per_ms,
        })
    return out
