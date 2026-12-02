"""Nefty 결과 — 학습 시간 측정, 평가, 모델 출력(IO_SCHEMA ②), 저장, 보고서를 한 파일에서 처리한다.

    import results
    model = results.fit(LGBMClassifier(random_state=42), ds)
    m = results.evaluate(model, ds)                 # valid 기준 (test는 최종 1회만: split="test")
    run_dir = results.save_run(model, ds, m, member="수성")

서비스: model, prep = results.load_run(run_dir); results.predict_output(model, raw_df, prep, "버전")
"""

from __future__ import annotations

import json
import platform
import subprocess
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import dataset as D

SHORT_NAMES = {"LGBMClassifier": "lgbm", "DecisionTreeClassifier": "dt", "RandomForestClassifier": "rf",
               "XGBClassifier": "xgb", "LogisticRegression": "lr"}


# ---- 학습 ------------------------------------------------------------------
def fit(model, ds: D.Dataset):
    """train으로 학습하고 걸린 시간을 모델에 기록한다 (보고서에 사용)."""
    t0 = time.time()
    model.fit(ds.X_train, ds.y_train)
    model.nefty_train_seconds_ = round(time.time() - t0, 1)
    print(f"학습 완료: {type(model).__name__} · {len(ds.X_train):,}건 · {model.nefty_train_seconds_}초")
    return model


# ---- 평가 ------------------------------------------------------------------
def metrics_from_proba(y_true, proba) -> dict:
    """정답(정수 id)과 확률 행렬(n, 5) → 팀 공통 지표."""
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss, recall_score
    y_true, proba = np.asarray(y_true), np.asarray(proba)
    labels = list(range(len(D.CLASSES)))
    y_pred = proba.argmax(axis=1)
    normal = D.CLASS_TO_ID["Normal"]
    is_normal = y_true == normal
    return {
        "n": int(len(y_true)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "normal_fpr": float((y_pred[is_normal] != normal).mean()) if is_normal.any() else None,
        "attack_recall_binary": float((y_pred[~is_normal] != normal).mean()) if (~is_normal).any() else None,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "recall_per_class": dict(zip(D.CLASSES, map(float, recall_score(
            y_true, y_pred, labels=labels, average=None, zero_division=0)))),
        "log_loss": float(log_loss(y_true, proba, labels=labels)),
        "brier": float(((proba - np.eye(len(labels))[y_true]) ** 2).sum(axis=1).mean()),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "classes": D.CLASSES,
    }


def latency(model, ds: D.Dataset, batch_sizes=(1, 256), repeats: int = 200) -> dict:
    """원본 레코드 → transform → predict_proba 까지의 시간(ms) — 서비스 기준."""
    X, out = ds.raw_sample, {}
    for bs in batch_sizes:
        times = []
        for i in range(repeats):
            start = (i * bs) % max(len(X) - bs, 1)
            t0 = time.perf_counter()
            model.predict_proba(D.transform(X.iloc[start:start + bs], ds.prep))
            times.append((time.perf_counter() - t0) * 1000)
        t = np.array(times)
        out[f"batch_{bs}"] = {"mean_ms": float(t.mean()), "p95_ms": float(np.percentile(t, 95)),
                              "throughput_rps": float(bs / (t.mean() / 1000))}
    return out


def evaluate(model, ds: D.Dataset, split: str = "valid", with_latency: bool = True) -> dict:
    """split("valid"/"test")에서 지표를 계산한다. test는 모델·특성을 확정한 뒤 1회만."""
    if split == "test":
        print("⚠️ test 평가: 최종 모델 확정 후 1회만 사용하세요.")
    X, y = (ds.X_valid, ds.y_valid) if split == "valid" else (ds.X_test, ds.y_test)
    m = {"split": split, **metrics_from_proba(y, model.predict_proba(X))}
    if with_latency:
        m["latency"] = latency(model, ds)
    print(f"[{split}] Macro F1 {m['macro_f1']:.4f} · 정상 오탐률 {m['normal_fpr'] * 100:.2f}% · "
          f"공격 탐지율 {m['attack_recall_binary'] * 100:.2f}%")
    return m


# ---- 모델 출력 (IO_SCHEMA ②) -------------------------------------------------
def predict_output(model, raw: pd.DataFrame, prep: dict, model_version: str) -> list[dict]:
    """원본 레코드(DataFrame) → 모델 출력 스키마 v1 목록. record_id 컬럼이 없으면 행 번호를 쓴다."""
    t0 = time.perf_counter()
    proba = model.predict_proba(D.transform(raw, prep))
    per_ms = (time.perf_counter() - t0) * 1000 / max(len(raw), 1)
    ids = raw["record_id"].tolist() if "record_id" in raw else list(range(len(raw)))
    return [{"record_id": rid, "predicted_label": D.CLASSES[int(p.argmax())],
             "probabilities": dict(zip(D.CLASSES, map(float, p))),
             "model_version": model_version, "inference_ms": per_ms} for rid, p in zip(ids, proba)]


# ---- 저장 ------------------------------------------------------------------
def _git(*args) -> str:
    try:
        return subprocess.check_output(["git", "-C", str(Path(__file__).resolve().parent), *args],
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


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


def _json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def save_run(model, ds: D.Dataset, metrics: dict | list[dict], member: str, model_name: str | None = None,
             note: str = "") -> Path:
    """Drive `05. 모델링 저장/runs/<run_id>/`에 모델·전처리 상태·지표·실행 정보·보고서를 저장한다.

    저장 파일: model.joblib, preprocess.json(transform에 넘길 상태), metrics.json, run_info.json, report.md
    """
    metrics = [metrics] if isinstance(metrics, dict) else list(metrics)
    model_name = model_name or SHORT_NAMES.get(type(model).__name__, type(model).__name__.lower())
    run_id = f"{datetime.now():%Y%m%d-%H%M}_{member}_{model_name}_{ds.prep['preprocess_id']}"
    run_dir = D.drive_paths(ds.info["drive_root"])["runs"] / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    secs = getattr(model, "nefty_train_seconds_", None)
    steps = list(ds.steps)
    steps.append(f"학습: {type(model).__name__}를 train {len(ds.X_train):,}건으로 학습했다"
                 + (f" ({secs}초)." if secs is not None else "."))
    for m in metrics:
        steps.append(f"평가({m['split']}): {m['n']:,}건에서 Macro F1 {m['macro_f1']:.4f}, "
                     f"정상 오탐률 {m['normal_fpr'] * 100:.2f}%, 공격 탐지율 {m['attack_recall_binary'] * 100:.2f}%.")
    steps.append(f"저장: 모델·전처리 상태·지표·실행 정보·보고서를 Drive `runs/{run_id}/`에 저장했다.")

    joblib.dump(model, run_dir / "model.joblib")
    _json(run_dir / "preprocess.json", ds.prep)
    _json(run_dir / "metrics.json", {m["split"]: m for m in metrics})
    _json(run_dir / "run_info.json", {
        "run_id": run_id, "member": member, "model": model_name, "model_class": type(model).__name__,
        "model_params": model.get_params() if hasattr(model, "get_params") else {},
        "train_seconds": secs, "ref": _git("rev-parse", "--abbrev-ref", "HEAD"), "commit": _git("rev-parse", "HEAD"),
        "libraries": library_versions(), "created_at": f"{datetime.now():%Y-%m-%d %H:%M}", "note": note,
        **{k: v for k, v in ds.info.items() if k != "steps"}, "steps": steps})
    (run_dir / "report.md").write_text(build_report(run_dir), encoding="utf-8")
    print("저장 위치:", run_dir)
    return run_dir


def load_run(run_dir: str | Path) -> tuple[object, dict]:
    """서비스용: 저장된 (모델, 전처리 상태)를 불러온다."""
    run_dir = Path(run_dir)
    return joblib.load(run_dir / "model.joblib"), json.loads((run_dir / "preprocess.json").read_text(encoding="utf-8"))


def compare_runs(drive_root: str | Path = "auto", split: str = "valid") -> pd.DataFrame:
    """runs 폴더의 metrics.json을 모아 비교표를 만든다 (Macro F1 높은 순)."""
    root = D.find_drive_root() if str(drive_root) == "auto" else Path(drive_root)
    rows = []
    for f in sorted(D.drive_paths(root)["runs"].glob("*/metrics.json")):
        m = json.loads(f.read_text(encoding="utf-8")).get(split)
        if m:
            rows.append({"run_id": f.parent.name, "macro_f1": m["macro_f1"], "normal_fpr": m["normal_fpr"],
                         "attack_recall": m["attack_recall_binary"], "accuracy": m["accuracy"]})
    return pd.DataFrame(rows).sort_values("macro_f1", ascending=False) if rows else pd.DataFrame(rows)


# ---- 보고서 ----------------------------------------------------------------
def _pct(v):
    return "-" if v is None else f"{v * 100:.2f}%"


def build_report(run_dir: str | Path) -> str:
    """저장된 json만으로 보고서(마크다운)를 만든다."""
    run_dir = Path(run_dir)
    info, metrics, prep = (json.loads((run_dir / f).read_text(encoding="utf-8"))
                           for f in ("run_info.json", "metrics.json", "preprocess.json"))
    L = [f"# 학습 결과 보고서 — {info['run_id']}", "",
         "> 아래 수치는 Colab 실행에서 실제로 얻은 출력(`metrics.json`, `run_info.json`)에서 자동 생성했다.", "",
         "## 1. 실험 개요", "", "| 항목 | 내용 |", "| --- | --- |",
         f"| 실행자 | {info['member']} |",
         f"| 모델 | {info['model_class']} |",
         f"| 전처리 | {prep['preprocess_id']} — {prep.get('description', '')} (특성 {len(prep['features'])}개) |",
         f"| 레이블 | {prep['label_version']}: {', '.join(prep['classes'])} |",
         f"| 분할 | {info['split_version']} (train {info['n_train']:,}건 사용) |",
         f"| 코드 | {info['ref']} @ `{info['commit'][:10]}` |",
         f"| 시드 | {info['seed']} |",
         f"| 라이브러리 | {', '.join(f'{k} {v}' for k, v in info['libraries'].items())} |", "",
         "## 2. 처리 과정", ""]
    L += [f"{i}. {s}" for i, s in enumerate(info["steps"], 1)] + [""]

    for n, (split, m) in enumerate(metrics.items(), 3):
        cls = m["classes"]
        L += [f"## {n}. {'검증(valid)' if split == 'valid' else '최종 시험(test)'} 성능", "",
              "| 지표 | 값 |", "| --- | --- |",
              f"| 표본 수 | {m['n']:,} |", f"| Macro F1 | {m['macro_f1']:.4f} |",
              f"| 정상 오탐률 (FPR) | {_pct(m['normal_fpr'])} |",
              f"| 공격 탐지율 (유형 무관) | {_pct(m['attack_recall_binary'])} |",
              f"| Accuracy | {m['accuracy']:.4f} |", f"| Log Loss | {m['log_loss']:.4f} |",
              f"| Brier Score | {m['brier']:.4f} |", "",
              "| 클래스 | Recall |", "| --- | --- |"]
        L += [f"| {c} | {_pct(r)} |" for c, r in m["recall_per_class"].items()] + [""]
        L += ["혼동행렬 (행: 실제, 열: 예측)", "", "| 실제 \\ 예측 | " + " | ".join(cls) + " |",
              "| --- | " + " | ".join("---" for _ in cls) + " |"]
        L += [f"| {cls[i]} | " + " | ".join(f"{x:,}" for x in row) + " |"
              for i, row in enumerate(m["confusion_matrix"])] + [""]
        if "latency" in m:
            L += ["추론 시간 (원본 레코드 → 전처리 → 예측)", "",
                  "| 배치 | 평균(ms) | P95(ms) | 처리량(건/초) |", "| --- | --- | --- | --- |"]
            L += [f"| {b.replace('batch_', '')} | {v['mean_ms']:.3f} | {v['p95_ms']:.3f} | {v['throughput_rps']:,.0f} |"
                  for b, v in m["latency"].items()] + [""]
    if "test" not in metrics:
        L += ["test: 미실행 — 모델·특성·임계값을 고정한 뒤 1회만 평가한다.", ""]
    L += ["## 해석 시 유의사항", "",
          "- 공개 IoT 데이터셋 결과로, 실제 쇼핑몰 트래픽 성능을 의미하지 않는다.",
          "- 학습에서 제외한 공격 그룹과 새로운 공격 유형의 탐지는 보장하지 않는다.",
          "- 분할이 행 단위 무작위라 같은 세션 데이터가 train·valid에 섞였을 수 있다 (성능 과대평가 가능).", ""]
    return "\n".join(L)
