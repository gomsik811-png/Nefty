"""Nefty 결과 — 학습 시간 측정, 평가, 모델 출력(IO_SCHEMA ②), 저장, 보고서를 한 파일에서 처리한다.

    import results
    model = results.fit(LGBMClassifier(random_state=42), ds)
    m = results.evaluate(model, ds)                 # valid 기준 (test는 최종 1회만: split="test")
    run_dir = results.save_run(model, ds, m, member="수성")
    th = results.analyze_thresholds(model, ds); results.save_thresholds(run_dir, th)   # EXP-05 임계값

저장된 run 이어서 쓰기: model, prep = results.load_run(run_dir)
    results.add_metrics(run_dir, results.evaluate(model, ds, "test"))   # 최종 test 1회 → metrics.json·report.md에 추가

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


# ---- 임계값 (EXP-05: 정상 후보 / 주의 / 공격 의심) ------------------------------
TIERS = ["정상 후보", "주의", "공격 의심"]
THRESHOLD_GRID = np.round(np.r_[0.001, 0.005, np.linspace(0.01, 0.99, 99), 0.995, 0.999], 4)
SCORE_BINS = [0, 0.001, 0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99, 0.999, 1.0000001]


def attack_score(proba) -> np.ndarray:
    """공격 점수 = 1 − P(Normal). 공격 유형과 관계없이 '공격일 확률'로 본다."""
    return 1.0 - np.asarray(proba)[:, D.CLASS_TO_ID["Normal"]]


def assign_tier(score, warn: float, alert: float) -> np.ndarray:
    """점수 → 단계 이름. score ≥ alert: 공격 의심, warn ≤ score < alert: 주의, 그 밖: 정상 후보."""
    score = np.asarray(score)
    return np.array(TIERS, dtype=object)[np.where(score >= alert, 2, np.where(score >= warn, 1, 0))]


def threshold_table(y_true, score, thresholds=THRESHOLD_GRID) -> pd.DataFrame:
    """임계값 t마다 'score ≥ t 이면 공격'으로 볼 때의 정상 오탐 건수·오탐률, 공격 놓침 건수·탐지율."""
    y_true, score = np.asarray(y_true), np.asarray(score)
    is_normal = y_true == D.CLASS_TO_ID["Normal"]
    ns, at = np.sort(score[is_normal]), np.sort(score[~is_normal])
    t = np.asarray(thresholds, dtype=float)
    flagged = len(ns) - np.searchsorted(ns, t, side="left")      # 정상 중 score ≥ t
    missed = np.searchsorted(at, t, side="left")                 # 공격 중 score < t
    return pd.DataFrame({"threshold": t, "normal_flagged": flagged, "normal_fpr": flagged / max(len(ns), 1),
                         "attack_missed": missed, "attack_recall": 1 - missed / max(len(at), 1)})


def score_distribution(y_true, score, bins=SCORE_BINS) -> pd.DataFrame:
    """점수 구간별 클래스 건수 + 확률 신뢰성(구간 평균 점수 vs 실제 공격 비율)."""
    y_true, score = np.asarray(y_true), np.asarray(score)
    labels = [f"{lo:g}~{min(hi, 1):g}" for lo, hi in zip(bins[:-1], bins[1:])]
    b = pd.cut(score, bins=bins, labels=labels, right=False)
    names = pd.Categorical(np.array(D.CLASSES)[y_true], categories=D.CLASSES)
    table = pd.crosstab(b, names, dropna=False).reindex(labels, fill_value=0)
    table.index, table.columns = pd.Index(labels), pd.Index([str(c) for c in table.columns])
    is_attack = pd.Series(y_true != D.CLASS_TO_ID["Normal"])
    g = pd.DataFrame({"bin": b, "score": score, "attack": is_attack}).groupby("bin", observed=False)
    table["mean_score"] = g["score"].mean().reindex(labels).to_numpy()
    table["attack_rate"] = g["attack"].mean().reindex(labels).to_numpy()
    table.index.name, table.columns.name = "score", None
    return table


def suggest_thresholds(table: pd.DataFrame, max_alert_fpr: float = 0.001,
                       min_warn_recall: float = 0.9999) -> dict:
    """threshold_table에서 기준값을 고른다.

    alert(공격 의심): 0.5 이상 중 정상 오탐률 ≤ max_alert_fpr 인 가장 낮은 값 → 경보는 거의 오탐 없이.
    warn(주의): alert 이하 중 공격 탐지율 ≥ min_warn_recall 인 가장 높은 값 → 주의까지 포함하면 공격을 거의 다 잡게.
    """
    hi = table[(table["threshold"] >= 0.5) & (table["normal_fpr"] <= max_alert_fpr)]
    alert = float(hi["threshold"].min()) if len(hi) else float(table["threshold"].max())
    lo = table[(table["threshold"] <= alert) & (table["attack_recall"] >= min_warn_recall)]
    warn = float(lo["threshold"].max()) if len(lo) else float(table["threshold"].min())
    return {"warn": warn, "alert": alert, "criteria": {"max_alert_fpr": max_alert_fpr,
                                                       "min_warn_recall": min_warn_recall}}


def tier_table(y_true, score, warn: float, alert: float) -> pd.DataFrame:
    """실제 클래스 × 단계 건수표 (행: 실제, 열: 단계)."""
    names = pd.Categorical(np.array(D.CLASSES)[np.asarray(y_true)], categories=D.CLASSES)
    tiers = pd.Categorical(assign_tier(score, warn, alert), categories=TIERS)
    t = pd.crosstab(names, tiers, dropna=False).reindex(index=D.CLASSES, columns=TIERS, fill_value=0)
    t.index, t.columns = pd.Index(D.CLASSES), pd.Index(TIERS)
    t.index.name, t.columns.name = "실제 \\ 단계", None
    return t


def analyze_thresholds(model, ds: D.Dataset, split: str = "valid", warn: float | None = None,
                       alert: float | None = None, max_alert_fpr: float = 0.001,
                       min_warn_recall: float = 0.9999) -> dict:
    """EXP-05: 공격 점수(1 − P(Normal))로 정상 후보 / 주의 / 공격 의심 기준을 정한다 (기본 valid).

    warn·alert를 주면 그 값으로, 없으면 suggest_thresholds 기준으로 고른다.
    반환: warn, alert, criteria, grid(임계값별 표), distribution(점수 구간표), tiers(클래스×단계), summary
    """
    if split == "test":
        print("⚠️ test로 임계값을 고르면 안 됩니다. test는 고정된 임계값을 확인할 때만 쓰세요.")
    X, y = (ds.X_valid, ds.y_valid) if split == "valid" else (ds.X_test, ds.y_test)
    score = attack_score(model.predict_proba(X))
    grid = threshold_table(y, score)
    chosen = suggest_thresholds(grid, max_alert_fpr, min_warn_recall)
    if warn is not None or alert is not None:
        chosen = {"warn": float(warn if warn is not None else chosen["warn"]),
                  "alert": float(alert if alert is not None else chosen["alert"]), "criteria": "manual"}
    if chosen["warn"] > chosen["alert"]:
        raise ValueError(f"warn({chosen['warn']})는 alert({chosen['alert']})보다 클 수 없습니다.")
    tiers = tier_table(y, score, chosen["warn"], chosen["alert"])
    normal, attack = tiers.loc["Normal"], tiers.drop(index="Normal").sum()
    summary = {"n": int(len(y)),
               "normal_alert_rate": float(normal["공격 의심"] / max(normal.sum(), 1)),
               "normal_warn_or_alert_rate": float((normal["주의"] + normal["공격 의심"]) / max(normal.sum(), 1)),
               "attack_alert_recall": float(attack["공격 의심"] / max(attack.sum(), 1)),
               "attack_warn_or_alert_recall": float((attack["주의"] + attack["공격 의심"]) / max(attack.sum(), 1)),
               "tier_counts": {k: int(v) for k, v in tiers.sum().items()}}
    print(f"[{split}] 주의 ≥ {chosen['warn']:g} · 공격 의심 ≥ {chosen['alert']:g}  "
          f"| 정상→공격 의심 {summary['normal_alert_rate'] * 100:.4f}% · 정상→주의 이상 "
          f"{summary['normal_warn_or_alert_rate'] * 100:.4f}% · 공격→공격 의심 "
          f"{summary['attack_alert_recall'] * 100:.4f}% · 공격→주의 이상 {summary['attack_warn_or_alert_recall'] * 100:.4f}%")
    print("단계별 건수:", summary["tier_counts"])
    if chosen["warn"] == chosen["alert"]:
        print("ℹ️ 주의 구간이 비었습니다: 이 기준에서는 모델이 정상·공격을 확신 있게 가릅니다. "
              "필요하면 warn을 직접 지정하세요 (예: warn=0.1).")
    return {"split": split, **chosen, "grid": grid, "distribution": score_distribution(y, score),
            "tiers": tiers, "summary": summary}


def save_thresholds(run_dir: str | Path, res: dict, note: str = "") -> Path:
    """analyze_thresholds 결과를 run 폴더의 thresholds.json에 저장하고 report.md를 다시 만든다."""
    run_dir = Path(run_dir)
    path = run_dir / "thresholds.json"
    _json(path, {"score": "1 - P(Normal)", "tiers": TIERS, "warn": res["warn"], "alert": res["alert"],
                 "split": res["split"], "criteria": res["criteria"], "summary": res["summary"],
                 "tier_table": {c: {k: int(v) for k, v in row.items()} for c, row in res["tiers"].iterrows()},
                 "created_at": f"{datetime.now():%Y-%m-%d %H:%M}", "note": note})
    (run_dir / "report.md").write_text(build_report(run_dir), encoding="utf-8")
    print("저장 위치:", path)
    return path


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
        "model_params_changed": _changed_params(model),
        "train_seconds": secs, "ref": _git("rev-parse", "--abbrev-ref", "HEAD"), "commit": _git("rev-parse", "HEAD"),
        "libraries": library_versions(), "created_at": f"{datetime.now():%Y-%m-%d %H:%M}", "note": note,
        **{k: v for k, v in ds.info.items() if k != "steps"}, "steps": steps})
    (run_dir / "report.md").write_text(build_report(run_dir), encoding="utf-8")
    print("저장 위치:", run_dir)
    return run_dir


def add_metrics(run_dir: str | Path, metrics: dict, note: str = "", overwrite: bool = False) -> Path:
    """이미 저장한 run에 지표 하나(주로 최종 test)를 추가하고 report.md를 다시 만든다.

    같은 split 지표가 이미 있으면 거부한다 (test는 1회만). 다시 써야 하는 이유가 있으면 overwrite=True.
    """
    run_dir = Path(run_dir)
    m_path, i_path = run_dir / "metrics.json", run_dir / "run_info.json"
    saved = json.loads(m_path.read_text(encoding="utf-8"))
    info = json.loads(i_path.read_text(encoding="utf-8"))
    split = metrics["split"]
    if split in saved and not overwrite:
        raise ValueError(f"{run_dir.name}에 {split} 지표가 이미 있습니다. "
                         f"{'test는 1회만 평가합니다. ' if split == 'test' else ''}다시 쓰려면 overwrite=True.")
    saved[split] = metrics
    info["steps"].append(f"평가({split}, {datetime.now():%Y-%m-%d %H:%M} 추가): {metrics['n']:,}건에서 "
                         f"Macro F1 {metrics['macro_f1']:.4f}, 정상 오탐률 {metrics['normal_fpr'] * 100:.2f}%, "
                         f"공격 탐지율 {metrics['attack_recall_binary'] * 100:.2f}%."
                         + f" 코드 {_git('rev-parse', 'HEAD')[:10]}."
                         + (f" 메모: {note}" if note else ""))
    _json(m_path, saved)
    _json(i_path, info)
    (run_dir / "report.md").write_text(build_report(run_dir), encoding="utf-8")
    print("추가 저장:", m_path)
    return m_path


def _changed_params(model) -> dict:
    """기본값과 다른 하이퍼파라미터만 (보고서 표시용). 기본값을 만들 수 없으면 빈 dict."""
    try:
        default = type(model)().get_params()
        return {k: v for k, v in model.get_params().items() if default.get(k, object()) != v}
    except Exception:
        return {}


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


def _param_text(info: dict) -> str:
    if "model_params_changed" not in info:
        return "기록 없음 (run_info.json의 model_params 참고)"
    p = info["model_params_changed"]
    return ", ".join(f"`{k}={v}`" for k, v in p.items()) if p else "모두 기본값"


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
         f"| 하이퍼파라미터 (기본값과 다른 것) | {_param_text(info)} |",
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
    th_path = run_dir / "thresholds.json"
    if th_path.exists():
        th = json.loads(th_path.read_text(encoding="utf-8"))
        s = th["summary"]
        L += ["## 임계값 (EXP-05)", "",
              f"공격 점수 = {th['score']} · 기준 데이터: {th['split']} · 선택 기준: {th['criteria']}", "",
              "| 단계 | 조건 |", "| --- | --- |",
              f"| 정상 후보 | 점수 < {th['warn']:g} |",
              f"| 주의 | {th['warn']:g} ≤ 점수 < {th['alert']:g} |",
              f"| 공격 의심 | 점수 ≥ {th['alert']:g} |", "",
              "| 지표 | 값 |", "| --- | --- |",
              f"| 정상 → 공격 의심 | {_pct(s['normal_alert_rate'])} |",
              f"| 정상 → 주의 이상 | {_pct(s['normal_warn_or_alert_rate'])} |",
              f"| 공격 → 공격 의심 | {_pct(s['attack_alert_recall'])} |",
              f"| 공격 → 주의 이상 | {_pct(s['attack_warn_or_alert_recall'])} |", "",
              "| 실제 \\ 단계 | " + " | ".join(th["tiers"]) + " |", "| --- | " + " | ".join("---" for _ in th["tiers"]) + " |"]
        L += [f"| {c} | " + " | ".join(f"{row[t]:,}" for t in th["tiers"]) + " |"
              for c, row in th["tier_table"].items()] + [""]
    if "test" not in metrics:
        L += ["test: 미실행 — 모델·특성·임계값을 고정한 뒤 1회만 평가한다.", ""]
    L += ["## 해석 시 유의사항", "",
          "- 공개 IoT 데이터셋 결과로, 실제 쇼핑몰 트래픽 성능을 의미하지 않는다.",
          "- 학습에서 제외한 공격 그룹과 새로운 공격 유형의 탐지는 보장하지 않는다.",
          _split_caveat(info.get("split_version", "")), ""]
    return "\n".join(L)


def _split_caveat(split_version: str) -> str:
    if split_version == "split_v1":
        return ("- split_v1(행 단위 무작위)이라 특성이 완전히 같은 행이 train·valid에 나뉘어 들어갔을 수 있다 "
                "(정상 오탐률 과대평가 가능, docs/EVAL_SELECTION §2).")
    return ("- 특성이 완전히 같은 행은 같은 split에 묶었지만(split_v2), 비슷한 Flow(같은 장치·짧은 간격)는 "
            "train·valid에 나뉠 수 있어 처음 보는 장치·기간에 대한 성능보다 낙관적일 수 있다 (docs/EVAL_SELECTION §2.6).")
