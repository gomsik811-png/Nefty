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
               "XGBClassifier": "xgb", "LogisticRegression": "lr", "MLPClassifier": "mlp"}


def describe_model(model) -> str:
    """모델 이름. Pipeline이면 단계를 화살표로 잇는다 (예: SimpleImputer → StandardScaler → LogisticRegression)."""
    steps = getattr(model, "steps", None)
    return " → ".join(type(s).__name__ for _, s in steps) if steps else type(model).__name__


def _core(model):
    """Pipeline이면 마지막 단계(실제 분류기)를 돌려준다."""
    steps = getattr(model, "steps", None)
    return steps[-1][1] if steps else model


# ---- 학습 ------------------------------------------------------------------
def fit(model, ds: D.Dataset):
    """train으로 학습하고 걸린 시간을 모델에 기록한다 (보고서에 사용)."""
    t0 = time.time()
    model.fit(ds.X_train, ds.y_train)
    model.nefty_train_seconds_ = round(time.time() - t0, 1)
    print(f"학습 완료: {describe_model(model)} · {len(ds.X_train):,}건 · {model.nefty_train_seconds_}초")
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
    core = type(_core(model)).__name__
    model_name = model_name or SHORT_NAMES.get(core, core.lower())
    run_id = f"{datetime.now():%Y%m%d-%H%M}_{member}_{model_name}_{ds.prep['preprocess_id']}"
    run_dir = D.drive_paths(ds.info["drive_root"])["runs"] / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    secs = getattr(model, "nefty_train_seconds_", None)
    steps = list(ds.steps)
    steps.append(f"학습: {describe_model(model)}를 train {len(ds.X_train):,}건으로 학습했다"
                 + (f" ({secs}초)." if secs is not None else "."))
    for m in metrics:
        steps.append(f"평가({m['split']}): {m['n']:,}건에서 Macro F1 {m['macro_f1']:.4f}, "
                     f"정상 오탐률 {m['normal_fpr'] * 100:.2f}%, 공격 탐지율 {m['attack_recall_binary'] * 100:.2f}%.")
    steps.append(f"저장: 모델·전처리 상태·지표·실행 정보·보고서를 Drive `runs/{run_id}/`에 저장했다.")

    joblib.dump(model, run_dir / "model.joblib")
    _json(run_dir / "preprocess.json", ds.prep)
    _json(run_dir / "metrics.json", {m["split"]: m for m in metrics})
    _json(run_dir / "run_info.json", {
        "run_id": run_id, "member": member, "model": model_name, "model_class": describe_model(model),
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


# ---- 모델 비교 보고서 ---------------------------------------------------------
def _load_json(run_dir: Path, name: str) -> dict:
    return json.loads((Path(run_dir) / name).read_text(encoding="utf-8"))


def comparison_table(run_dirs, split: str = "valid") -> pd.DataFrame:
    """run 폴더 여러 개의 지표를 한 표로 모은다 (Macro F1 높은 순)."""
    rows = []
    for d in map(Path, run_dirs):
        info, m = _load_json(d, "run_info.json"), _load_json(d, "metrics.json")[split]
        lat = m.get("latency", {})
        rows.append({"run_id": info["run_id"], "model": info["model"], "model_class": info["model_class"],
                     "preprocess": info.get("preprocess_id") or _load_json(d, "preprocess.json")["preprocess_id"],
                     "split_version": info["split_version"], "n_train": info["n_train"],
                     "train_seconds": info.get("train_seconds"),
                     "macro_f1": m["macro_f1"], "normal_fpr": m["normal_fpr"],
                     "attack_recall": m["attack_recall_binary"], "accuracy": m["accuracy"],
                     "log_loss": m["log_loss"], "brier": m["brier"],
                     **{f"recall_{c}": r for c, r in m["recall_per_class"].items()},
                     "latency_1_ms": lat.get("batch_1", {}).get("mean_ms"),
                     "latency_256_ms": lat.get("batch_256", {}).get("mean_ms"),
                     "throughput_256_rps": lat.get("batch_256", {}).get("throughput_rps"),
                     "normal_fp": sum(m["confusion_matrix"][0][1:]),   # Normal(0번 클래스)을 공격으로 예측한 건수
                     "n_normal": sum(m["confusion_matrix"][0])})
    return pd.DataFrame(rows).sort_values("macro_f1", ascending=False).reset_index(drop=True)


def apply_selection_rule(table: pd.DataFrame, baseline: str = "lgbm", tie_pp: float = 0.5) -> pd.DataFrame:
    """EVAL_SELECTION §3 규칙: ① 관문(FPR ≤ 기준, Attack Recall ≥ 기준) → ② Macro F1 순위 → ③ 0.5%p 이내 동점 표시."""
    base = table[table["model"] == baseline]
    if base.empty:
        raise ValueError(f"기준 모델 '{baseline}' 실행이 비교 목록에 없습니다.")
    b = base.iloc[0]
    t = table.copy()
    t["gate"] = (t["normal_fpr"] <= b["normal_fpr"]) & (t["attack_recall"] >= b["attack_recall"])
    passed = t[t["gate"]].sort_values("macro_f1", ascending=False)
    t["rank"] = t["run_id"].map({r: i for i, r in enumerate(passed["run_id"], 1)})
    top = passed["macro_f1"].max() if len(passed) else np.nan
    t["tie_with_top"] = t["gate"] & ((top - t["macro_f1"]) * 100 <= tie_pp)
    return t


def save_comparison(run_dirs, member: str, baseline: str = "lgbm", title: str = "비교 모델 실험") -> Path:
    """비교 보고서(comparison.md)와 표(comparison.csv)를 Drive `05. 모델링 저장/comparisons/<시각>_<이름>/`에 저장한다."""
    run_dirs = [Path(d) for d in run_dirs]
    t = apply_selection_rule(comparison_table(run_dirs), baseline=baseline)
    out = run_dirs[0].parent.parent / "comparisons" / f"{datetime.now():%Y%m%d-%H%M}_{member}"
    out.mkdir(parents=True, exist_ok=False)
    t.to_csv(out / "comparison.csv", index=False, encoding="utf-8-sig")
    info0 = _load_json(run_dirs[0], "run_info.json")
    b = t[t["model"] == baseline].iloc[0]

    def f4(v):
        return "-" if v is None or pd.isna(v) else f"{v:.4f}"

    def ms(v):
        return "-" if v is None or pd.isna(v) else f"{v:.3f}"

    L = [f"# {title} — {out.name}", "",
         "> 아래 수치는 Colab 실행에서 실제로 얻은 출력(각 run의 `metrics.json`, `run_info.json`)에서 자동 생성했다.", "",
         "## 1. 실험 조건 (모든 모델 동일)", "", "| 항목 | 내용 |", "| --- | --- |",
         f"| 데이터 | 통합 CSV, label-v1 5개 클래스 |",
         f"| 분할 | {info0['split_version']} · train {info0['n_train']:,}건 · valid {info0['split_sizes']['valid']:,}건 (test 미사용) |",
         f"| 입력 특성 | 전처리 `{b['preprocess']}` — 모든 모델이 같은 특성 행렬을 받음 |",
         f"| 코드 | {info0['ref']} @ `{info0['commit'][:10]}` |",
         f"| 시드 | {info0['seed']} |",
         f"| 기준 모델 | `{b['run_id']}` ({b['model_class']}) |", "",
         "스케일에 민감한 모델(로지스틱 회귀, MLP)은 결측 대체·표준화를 모델 Pipeline 안에 넣었다. "
         "이 대체값·평균·표준편차도 train에서만 계산된다.", "",
         "## 2. 결과 요약 (valid, Macro F1 높은 순)", "",
         "| 순위 | 모델 | Macro F1 | Normal FPR | Attack Recall | 관문 | 학습(초) | 추론 1건(ms) | 256건(ms) |",
         "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in t.sort_values(["gate", "macro_f1"], ascending=[False, False]).itertuples():
        rank = int(r.rank) if pd.notna(r.rank) else "-"
        mark = " (기준)" if r.run_id == b["run_id"] else ""
        L.append(f"| {rank} | {r.model}{mark} | {r.macro_f1:.4f} | {_pct(r.normal_fpr)} ({int(r.normal_fp):,}/{int(r.n_normal):,}) | "
                 f"{_pct(r.attack_recall)} | {'통과' if r.gate else '탈락'}{' · 동점권' if r.tie_with_top else ''} | "
                 f"{r.train_seconds if pd.notna(r.train_seconds) else '-'} | {ms(r.latency_1_ms)} | {ms(r.latency_256_ms)} |")
    L += ["", "- 관문: Normal FPR ≤ 기준 모델 **그리고** Attack Recall ≥ 기준 모델 (EVAL_SELECTION §3.1).",
          "- 동점권: 관문 통과 모델 중 1위와 Macro F1 차이 0.5%p 이내 (§3.2). 동점권 안에서는 FPR → 추론 시간 순으로 고른다.",
          "- 추론 시간은 원본 레코드 → 전처리 → 예측 기준이며, 같은 런타임에서 잰 값끼리만 비교한다.", "",
          "## 3. 클래스별 재현율 (valid)", "",
          "| 모델 | " + " | ".join(D.CLASSES) + " |", "| --- | " + " | ".join("---" for _ in D.CLASSES) + " |"]
    for r in t.itertuples():
        L.append(f"| {r.model} | " + " | ".join(_pct(getattr(r, f'recall_{c}')) for c in D.CLASSES) + " |")
    L += ["", "## 4. 확률 품질 (valid)", "", "| 모델 | Log Loss | Brier | Accuracy |", "| --- | --- | --- | --- |"]
    L += [f"| {r.model} | {f4(r.log_loss)} | {f4(r.brier)} | {f4(r.accuracy)} |" for r in t.itertuples()]
    L += ["", "## 5. 모델별 설정과 보고서", "", "| 모델 | 구성 | 실행 폴더 |", "| --- | --- | --- |"]
    L += [f"| {r.model} | {r.model_class} | `runs/{r.run_id}/` (report.md) |" for r in t.itertuples()]
    L += ["", "## 6. 해석 시 유의사항", "",
          "- 모든 모델은 기본에 가까운 하이퍼파라미터로 한 번만 학습했다. 튜닝 결과가 아니다.",
          "- split_v2는 값이 완전히 같은 행만 묶으므로, 비슷한 Flow 누수로 점수가 낙관적일 수 있다 (EVAL_SELECTION §2.6).",
          "- 공개 IoT 데이터셋 결과로, 실제 쇼핑몰 트래픽 성능을 의미하지 않는다.", ""]
    (out / "comparison.md").write_text("\n".join(L), encoding="utf-8")
    print("비교 보고서:", out / "comparison.md")
    return out
