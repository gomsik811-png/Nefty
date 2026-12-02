"""기준선(raw) vs 명현 후보(myeonghyun_direction) 비교 — 같은 split_v1 train/valid, 모델 설정 고정.

Colab 실행 예 (Drive 마운트 후, 저장소를 /content/Nefty에 clone·checkout 했다고 가정):

    !python /content/Nefty/experiments/compare_direction.py \
        --merged "$DRIVE_ROOT/03. 데이터 전처리 소스 및 결과 파일/merged/ids_original_merged.csv" \
        --split  "$DRIVE_ROOT/03. 데이터 전처리 소스 및 결과 파일/splits/split_v1.csv" \
        --out    "$DRIVE_ROOT/05. 모델링 저장/runs"

- 학습은 train, 평가는 valid만 쓴다. test 행은 읽는 단계에서 버려 어떤 계산에도 쓰지 않는다.
- 두 전처리는 같은 학습 행·같은 모델 설정(기본: 팀 기준선과 같은 기본 하이퍼파라미터, seed 42)을 쓴다.
- 결과: <out>/<YYYYMMDD-HHMM>_명현_compare_direction/ 에 results.json, report.md, 전처리별 manifest.json.
  --save-models를 주면 Pipeline(model.joblib)도 저장한다 (서비스에서 같은 변환 재사용).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402

from nefty_prep.columns import ATTACKS, CLASSES, RAW_FEATURES_V1  # noqa: E402
from nefty_prep.preprocessors import get_preprocessor  # noqa: E402

SEED = 42
PREPROCESS_IDS = ("raw", "myeonghyun_direction")
NORMAL = 0


# ------------------------------------------------------------------ 데이터
def load_train_valid(merged_csv: str | Path, split_csv: str | Path, chunksize: int = 500_000) -> dict:
    """통합 CSV + 공통 분할 → {'train','valid'} DataFrame (원본 특성 + y). test 행은 버린다."""
    split = pd.read_csv(split_csv, usecols=["row_id", "split"])
    split_counts = split["split"].value_counts().to_dict()
    if "test" not in split_counts:
        raise ValueError(f"분할 파일에 test가 없습니다. 팀 공통 분할이 맞는지 확인하세요: {split_counts}")
    keep = split[split["split"].isin(["train", "valid"])].set_index("row_id")["split"]

    header = pd.read_csv(merged_csv, nrows=0).columns
    need = ["row_id", "label_v1", *RAW_FEATURES_V1]
    missing = [c for c in need if c not in header]
    if missing:
        raise KeyError(f"통합 CSV에 필요한 컬럼이 없습니다: {missing[:10]}")

    parts = []
    for chunk in pd.read_csv(merged_csv, usecols=need, chunksize=chunksize, low_memory=False):
        chunk = chunk[chunk["label_v1"].isin(CLASSES)]
        chunk = chunk[chunk["row_id"].isin(keep.index)]
        f64 = chunk.select_dtypes("float64").columns
        chunk[f64] = chunk[f64].astype("float32")
        parts.append(chunk)
    df = pd.concat(parts, ignore_index=True)
    df["split"] = df["row_id"].map(keep)
    df["y"] = df["label_v1"].map({c: i for i, c in enumerate(CLASSES)}).astype("int8")
    out = {s: df[df["split"] == s].drop(columns=["split"]).reset_index(drop=True) for s in ("train", "valid")}
    info = {"split_file_counts": split_counts, "loaded": {s: len(v) for s, v in out.items()},
            "test_rows_excluded": int(split_counts.get("test", 0))}
    return {**out, "info": info}


def sample_train(train: pd.DataFrame, per_class: int | None, seed: int = SEED) -> pd.DataFrame:
    """학습 행만 클래스별 최대 per_class건 (두 전처리에 같은 행을 쓴다). None이면 전체."""
    if not per_class:
        return train
    shuffled = train.sample(frac=1.0, random_state=seed)
    keep = shuffled.groupby("y").cumcount() < per_class
    return shuffled[keep].sort_index().reset_index(drop=True)


# ------------------------------------------------------------------ 모델
def build_model(name: str, params: dict | None = None):
    params = dict(params or {})
    if name == "dt":
        from sklearn.tree import DecisionTreeClassifier
        return DecisionTreeClassifier(random_state=SEED, **params)
    if name == "lgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(random_state=SEED, verbose=-1, **params)
    raise ValueError(f"모델은 dt / lgbm 중 하나: {name}")


# ------------------------------------------------------------------ 평가
def recall_report(y_true, y_pred) -> dict:
    """공격 4종 재현율·놓친 건수, 정상 오탐률, Macro F1, 혼동행렬."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    k = len(CLASSES)
    cm = np.zeros((k, k), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    attacks = {}
    for i, name in enumerate(CLASSES):
        if i == NORMAL:
            continue
        n = int(cm[i].sum())
        hit = int(cm[i, i])
        attacks[name] = {
            "n": n,
            "recall": hit / n if n else None,
            "missed": n - hit,                         # 다른 클래스로 예측 (유형을 놓침)
            "missed_as_normal": int(cm[i, NORMAL]),    # 그중 정상으로 예측 (공격 자체를 놓침)
            "confused_with": {CLASSES[j]: int(cm[i, j]) for j in range(k) if j != i and cm[i, j]},
        }
    n_normal = int(cm[NORMAL].sum())
    false_alarm = n_normal - int(cm[NORMAL, NORMAL])
    return {
        "attacks": attacks,
        "attack_missed_total": sum(a["missed"] for a in attacks.values()),
        "attack_missed_as_normal_total": sum(a["missed_as_normal"] for a in attacks.values()),
        "normal": {"n": n_normal, "false_alarms": false_alarm,
                   "fpr": false_alarm / n_normal if n_normal else None},
        "macro_f1": float(f1_score(y_true, y_pred, labels=list(range(k)), average="macro", zero_division=0)),
        "confusion_matrix": cm.tolist(),
        "classes": list(CLASSES),
    }


def single_flow_latency(pipe: Pipeline, records: list[pd.DataFrame], warmup: int = 20) -> dict:
    """Flow 1건(1행 DataFrame)씩 전처리만 / 전처리+추론 시간(ms)."""
    prep = pipe.steps[0][1]
    for r in records[:warmup]:
        pipe.predict_proba(r)

    def measure(fn):
        t = []
        for r in records:
            t0 = time.perf_counter()
            fn(r)
            t.append((time.perf_counter() - t0) * 1000)
        t = np.asarray(t)
        return {"mean_ms": float(t.mean()), "p50_ms": float(np.percentile(t, 50)),
                "p95_ms": float(np.percentile(t, 95))}

    return {"n": len(records), "preprocess": measure(prep.transform), "end_to_end": measure(pipe.predict_proba)}


# ------------------------------------------------------------------ 실행
def run_comparison(train: pd.DataFrame, valid: pd.DataFrame, models=("dt", "lgbm"),
                   model_params: dict | None = None, latency_n: int = 200, out_dir: Path | None = None,
                   save_models: bool = False, log=print) -> dict:
    """같은 train/valid·같은 모델 설정에서 전처리만 바꿔 비교한다."""
    X_tr, y_tr = train.drop(columns=["y", "label_v1", "row_id"]), train["y"].to_numpy()
    X_va, y_va = valid.drop(columns=["y", "label_v1", "row_id"]), valid["y"].to_numpy()
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(X_va), size=min(latency_n, len(X_va)), replace=False)
    one_row = [X_va.iloc[[i]] for i in idx]  # 두 전처리·두 모델에 같은 레코드

    results = []
    for model_name in models:
        params = (model_params or {}).get(model_name, {})
        for prep_id in PREPROCESS_IDS:
            pipe = Pipeline([("prep", get_preprocessor(prep_id)), ("model", build_model(model_name, params))])
            t0 = time.perf_counter()
            pipe.fit(X_tr, y_tr)
            fit_s = time.perf_counter() - t0
            pred = pipe.predict(X_va)
            row = {"model": model_name, "model_params": params, "preprocess_id": prep_id,
                   "n_features": len(pipe.steps[0][1].feature_names_), "fit_seconds": round(fit_s, 2),
                   "valid": recall_report(y_va, pred), "latency": single_flow_latency(pipe, one_row)}
            results.append(row)
            log(f"[{model_name} / {prep_id}] 공격 놓침 {row['valid']['attack_missed_total']:,}건, "
                f"정상 오탐률 {row['valid']['normal']['fpr']:.4%}, 학습 {fit_s:,.1f}s")
            if out_dir is not None:
                manifest = pipe.steps[0][1].manifest()
                (out_dir / f"manifest_{prep_id}.json").write_text(
                    json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
                if save_models:
                    import joblib
                    joblib.dump(pipe, out_dir / f"model_{model_name}_{prep_id}.joblib")
    return {"results": results}


def to_markdown(summary: dict) -> str:
    lines = ["# 전처리 비교: raw vs myeonghyun_direction (valid)", "",
             f"- 분할: {summary['info']['split_file_counts']} 중 train {summary['info']['n_train']:,} "
             f"/ valid {summary['info']['loaded']['valid']:,} 사용, test {summary['info']['test_rows_excluded']:,}행 미사용",
             f"- 학습 표본: {summary['info']['train_sample']}", f"- 실행: {summary['run']}", ""]
    head = "| 모델 | 전처리 | " + " | ".join(f"{a} 재현율 / 놓침" for a in ATTACKS) + \
           " | 공격 놓침 합계 (정상으로) | 정상 오탐률 | Macro F1 | 1건 전처리 ms | 1건 전처리+추론 ms |"
    lines += [head, "|" + " --- |" * (head.count("|") - 1)]
    for r in summary["results"]:
        v = r["valid"]
        cells = [f"{v['attacks'][a]['recall']:.4%} / {v['attacks'][a]['missed']:,}" for a in ATTACKS]
        lines.append(f"| {r['model']} | {r['preprocess_id']} | " + " | ".join(cells) +
                     f" | {v['attack_missed_total']:,} ({v['attack_missed_as_normal_total']:,}) | "
                     f"{v['normal']['fpr']:.4%} | {v['macro_f1']:.4f} | "
                     f"{r['latency']['preprocess']['mean_ms']:.3f} | {r['latency']['end_to_end']['mean_ms']:.3f} |")
    lines += ["", "## 놓친 건수 변화 (후보 − 기준선, 음수가 개선)", "",
              "| 모델 | " + " | ".join(ATTACKS) + " | 합계 | 정상 오탐 건수 |",
              "|" + " --- |" * (len(ATTACKS) + 3)]
    by = {(r["model"], r["preprocess_id"]): r["valid"] for r in summary["results"]}
    for m in dict.fromkeys(r["model"] for r in summary["results"]):
        base, cand = by.get((m, "raw")), by.get((m, "myeonghyun_direction"))
        if base and cand:
            d = [cand["attacks"][a]["missed"] - base["attacks"][a]["missed"] for a in ATTACKS]
            lines.append(f"| {m} | " + " | ".join(f"{x:+,}" for x in d) +
                         f" | {sum(d):+,} | {cand['normal']['false_alarms'] - base['normal']['false_alarms']:+,} |")
    lines += ["", "> Colab에서 실제로 실행한 출력만 결과로 기록한다. test는 최종 모델 평가 전까지 사용하지 않는다."]
    return "\n".join(lines) + "\n"


def _git_commit() -> str | None:
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="raw vs myeonghyun_direction 전처리 비교 (split_v1 train/valid)")
    p.add_argument("--merged", required=True, help="ids_original_merged.csv")
    p.add_argument("--split", required=True, help="splits/split_v1.csv (row_id, split)")
    p.add_argument("--out", required=True, help="결과를 만들 상위 폴더 (예: 05. 모델링 저장/runs)")
    p.add_argument("--models", default="dt,lgbm", help="dt,lgbm")
    p.add_argument("--model-params", default="{}", help='모델별 고정 설정 JSON, 예: {"lgbm": {"n_estimators": 200}}')
    p.add_argument("--train-sample-per-class", type=int, help="train만 클래스별 최대 N건 (기본: 전체)")
    p.add_argument("--latency-n", type=int, default=200, help="1건 추론 시간 측정 레코드 수")
    p.add_argument("--save-models", action="store_true", help="Pipeline joblib도 저장")
    args = p.parse_args(argv)

    out_dir = Path(args.out) / f"{datetime.now():%Y%m%d-%H%M}_명현_compare_direction"
    out_dir.mkdir(parents=True, exist_ok=False)
    data = load_train_valid(args.merged, args.split)
    train = sample_train(data["train"], args.train_sample_per_class)
    print(f"train {len(train):,} / valid {len(data['valid']):,} (test {data['info']['test_rows_excluded']:,}행 미사용)")

    import sklearn
    versions = {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__,
                "scikit-learn": sklearn.__version__}
    try:
        import lightgbm
        versions["lightgbm"] = lightgbm.__version__
    except ImportError:
        pass
    out = run_comparison(train, data["valid"], models=[m for m in args.models.split(",") if m],
                         model_params=json.loads(args.model_params), latency_n=args.latency_n,
                         out_dir=out_dir, save_models=args.save_models)
    summary = {
        "run": {"commit": _git_commit(), "seed": SEED, "versions": versions, "machine": platform.platform(),
                "split_file": str(args.split), "split_md5": _md5(Path(args.split)),
                "created_at": f"{datetime.now():%Y-%m-%d %H:%M}"},
        "info": {**data["info"], "n_train": len(train),
                 "train_sample": f"클래스별 최대 {args.train_sample_per_class:,}건" if args.train_sample_per_class
                 else "train 전체 (샘플링·균형화 없음)"},
        **out,
    }
    (out_dir / "results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    report = to_markdown(summary)
    (out_dir / "report.md").write_text(report, encoding="utf-8")
    print(report)
    print("저장 위치:", out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
