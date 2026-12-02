"""raw vs myeonghyun_direction 비교 결과 재검증 — 같은 split_v1 train/valid, 모델 설정 고정, test 미사용.

compare_direction.py 1회 결과가 우연인지 확인한다.

1. 재실행 일치: 같은 설정으로 raw를 다시 학습해 valid 예측이 같은지 (학습 자체의 흔들림)
2. McNemar 검정: 같은 valid 행에서 raw만 틀린 건수 vs 후보만 틀린 건수 (전체·공격·정상)
3. 정상 오탐 분해: 정상을 어떤 공격으로 봤는지, raw 오탐 행을 후보가 맞혔는지
4. 파생 특성 중요도: 후보 모델이 파생 5개를 실제로 쓰는지
5. train 재표본 반복: train에서 클래스별 같은 비율을 seed만 바꿔 뽑아 반복 → 변화가 매번 같은 방향인지
6. Flow 1건 시간: raw·후보를 번갈아 측정한 p50·p95, 순수 Python derive_record 시간

Colab 실행 예:

    !python /content/Nefty/experiments/verify_direction.py \
        --merged "$DRIVE_ROOT/03. 데이터 전처리 소스 및 결과 파일/merged/ids_original_merged.csv" \
        --split  "$DRIVE_ROOT/03. 데이터 전처리 소스 및 결과 파일/splits/split_v1.csv" \
        --out    "$DRIVE_ROOT/05. 모델링 저장/runs"

결과: <out>/<YYYYMMDD-HHMM>_명현_verify_direction/ 에 results.json, report.md.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402

import compare_direction as cd  # noqa: E402
from nefty_prep.columns import ATTACKS, CLASSES  # noqa: E402
from nefty_prep.direction import DIRECTION_FEATURES, derive_record  # noqa: E402
from nefty_prep.preprocessors import get_preprocessor  # noqa: E402
from verify_stats import mcnemar_exact_p, summarize_deltas  # noqa: E402

RAW, CAND = cd.PREPROCESS_IDS
NORMAL = cd.NORMAL
DROP = ["y", "label_v1", "row_id"]


def fit_pipe(prep_id: str, model_name: str, params: dict, X, y) -> tuple[Pipeline, float]:
    pipe = Pipeline([("prep", get_preprocessor(prep_id)), ("model", cd.build_model(model_name, params))])
    t0 = time.perf_counter()
    pipe.fit(X, y)
    return pipe, time.perf_counter() - t0


def paired_test(y, pred_raw, pred_cand) -> dict:
    """전체·공격·정상 행에서 McNemar (b: raw만 틀림, c: 후보만 틀림)."""
    raw_ok, cand_ok = pred_raw == y, pred_cand == y
    out = {}
    for name, mask in (("all", np.ones_like(y, dtype=bool)), ("attacks", y != NORMAL), ("normal", y == NORMAL)):
        b = int((~raw_ok & cand_ok & mask).sum())
        c = int((raw_ok & ~cand_ok & mask).sum())
        out[name] = {"rows": int(mask.sum()), "raw_only_wrong": b, "cand_only_wrong": c,
                     "net_fixed": b - c, "p_value": mcnemar_exact_p(b, c)}
    return out


def normal_false_alarms(y, pred_raw, pred_cand) -> dict:
    normal = y == NORMAL
    raw_fp, cand_fp = normal & (pred_raw != NORMAL), normal & (pred_cand != NORMAL)

    def by_class(mask, pred):
        vals, counts = np.unique(pred[mask], return_counts=True)
        return {CLASSES[int(v)]: int(n) for v, n in zip(vals, counts)}

    return {"raw": {"total": int(raw_fp.sum()), "as": by_class(raw_fp, pred_raw)},
            "cand": {"total": int(cand_fp.sum()), "as": by_class(cand_fp, pred_cand)},
            "raw_fp_fixed_by_cand": int((raw_fp & ~cand_fp).sum()),
            "new_fp_in_cand": int((cand_fp & ~raw_fp).sum())}


def derived_importance(pipe: Pipeline) -> dict:
    names = pipe.named_steps["prep"].feature_names_
    model = pipe.named_steps["model"]
    if hasattr(model, "booster_"):
        imp, kind = model.booster_.feature_importance(importance_type="gain"), "lightgbm gain"
    else:
        imp, kind = model.feature_importances_, "sklearn impurity"
    imp = np.asarray(imp, dtype=float)
    total = float(imp.sum()) or 1.0
    order = np.argsort(-imp)
    rank = {names[i]: r + 1 for r, i in enumerate(order)}
    return {"kind": kind, "n_features": len(names),
            "derived_share": float(sum(imp[names.index(f)] for f in DIRECTION_FEATURES) / total),
            "features": {f: {"share": float(imp[names.index(f)] / total), "rank": rank[f]}
                         for f in DIRECTION_FEATURES},
            "top10": [names[i] for i in order[:10]]}


def interleaved_latency(pipes: dict, X_va: pd.DataFrame, n: int, warmup: int = 30) -> dict:
    """raw·후보를 같은 레코드에서 번갈아 측정 (순서도 번갈아). p50·p95 중심."""
    rng = np.random.default_rng(cd.SEED + 1)
    idx = rng.choice(len(X_va), size=min(n, len(X_va)), replace=False)
    rows = [X_va.iloc[[i]] for i in idx]
    dicts = [r.iloc[0].to_dict() for r in rows]
    for r in rows[:warmup]:
        for p in pipes.values():
            p.predict_proba(r)
    t = {k: {"preprocess": [], "end_to_end": []} for k in pipes}
    keys = list(pipes)
    for i, r in enumerate(rows):
        for k in (keys if i % 2 == 0 else keys[::-1]):
            p = pipes[k]
            t0 = time.perf_counter()
            p.named_steps["prep"].transform(r)
            t1 = time.perf_counter()
            p.predict_proba(r)
            t2 = time.perf_counter()
            t[k]["preprocess"].append((t1 - t0) * 1000)
            t[k]["end_to_end"].append((t2 - t1) * 1000)
    derive = []
    for d in dicts:
        t0 = time.perf_counter()
        derive_record(d)
        derive.append((time.perf_counter() - t0) * 1000)

    def stats(v):
        v = np.asarray(v)
        return {"p50_ms": float(np.percentile(v, 50)), "p95_ms": float(np.percentile(v, 95)),
                "mean_ms": float(v.mean())}

    out = {k: {m: stats(v) for m, v in d.items()} for k, d in t.items()}
    out["derive_record_pure_python"] = stats(derive)
    out["n"] = len(rows)
    return out


def missed_summary(rep: dict) -> dict:
    return {"missed": {a: rep["attacks"][a]["missed"] for a in ATTACKS},
            "missed_total": rep["attack_missed_total"], "missed_as_normal": rep["attack_missed_as_normal_total"],
            "normal_false_alarms": rep["normal"]["false_alarms"], "macro_f1": rep["macro_f1"]}


def run(train, valid, models, model_params, repeats, frac, latency_n, log=print) -> dict:
    X_tr, y_tr = train.drop(columns=DROP), train["y"].to_numpy()
    X_va, y_va = valid.drop(columns=DROP), valid["y"].to_numpy()
    out = {"full_train": {}, "resample": {}}

    for m in models:
        params = model_params.get(m, {})
        pipes, preds, fit_s = {}, {}, {}
        for prep_id in (RAW, CAND):
            pipes[prep_id], fit_s[prep_id] = fit_pipe(prep_id, m, params, X_tr, y_tr)
            preds[prep_id] = pipes[prep_id].predict(X_va)
        refit, _ = fit_pipe(RAW, m, params, X_tr, y_tr)
        pred_refit = refit.predict(X_va)
        reps = {k: cd.recall_report(y_va, v) for k, v in preds.items()}
        full = {
            "fit_seconds": {k: round(v, 1) for k, v in fit_s.items()},
            "summary": {k: missed_summary(v) for k, v in reps.items()},
            "refit_same_predictions": bool((pred_refit == preds[RAW]).all()),
            "refit_diff_rows": int((pred_refit != preds[RAW]).sum()),
            "refit_summary": missed_summary(cd.recall_report(y_va, pred_refit)),
            "mcnemar": paired_test(y_va, preds[RAW], preds[CAND]),
            "normal_false_alarms": normal_false_alarms(y_va, preds[RAW], preds[CAND]),
            "derived_importance": derived_importance(pipes[CAND]),
            "latency": interleaved_latency(pipes, X_va, latency_n),
        }
        out["full_train"][m] = full
        mc = full["mcnemar"]["all"]
        log(f"[{m} 전체 train] raw 재실행 예측 차이 {full['refit_diff_rows']:,}행, "
            f"McNemar raw만 틀림 {mc['raw_only_wrong']:,} / 후보만 틀림 {mc['cand_only_wrong']:,} (p={mc['p_value']:.3g})")
        del pipes, refit

        rows = []
        for r in range(repeats):
            seed = cd.SEED + 100 + r
            sub = train.groupby("y", group_keys=False).sample(frac=frac, random_state=seed)
            Xs, ys = sub.drop(columns=DROP), sub["y"].to_numpy()
            row = {"repeat": r + 1, "seed": seed, "n_train": len(sub)}
            for prep_id in (RAW, CAND):
                pipe, _ = fit_pipe(prep_id, m, params, Xs, ys)
                row[prep_id] = missed_summary(cd.recall_report(y_va, pipe.predict(X_va)))
            row["delta_missed_total"] = row[CAND]["missed_total"] - row[RAW]["missed_total"]
            row["delta_normal_fp"] = row[CAND]["normal_false_alarms"] - row[RAW]["normal_false_alarms"]
            rows.append(row)
            log(f"[{m} 재표본 {r + 1}/{repeats}] 놓침 변화 {row['delta_missed_total']:+,}, "
                f"정상 오탐 변화 {row['delta_normal_fp']:+,}")
        out["resample"][m] = {
            "frac": frac, "rows": rows,
            "missed_total": summarize_deltas([x["delta_missed_total"] for x in rows]),
            "normal_fp": summarize_deltas([x["delta_normal_fp"] for x in rows]),
            "per_attack": {a: summarize_deltas([x[CAND]["missed"][a] - x[RAW]["missed"][a] for x in rows])
                           for a in ATTACKS},
        }
    return out


def _fmt_p(p: float) -> str:
    return f"{p:.2e}" if p < 1e-3 else f"{p:.3f}"


def to_markdown(s: dict) -> str:
    L = ["# 재검증: raw vs myeonghyun_direction (valid)", "",
         f"- 분할: train {s['info']['n_train']:,} / valid {s['info']['loaded']['valid']:,} 사용, "
         f"test {s['info']['test_rows_excluded']:,}행 미사용",
         f"- 모델 설정 고정: {s['config']['model_params'] or '기본값'}, random_state={cd.SEED}",
         f"- 재표본: train 클래스별 {s['config']['frac']:.0%} × {s['config']['repeats']}회 (seed만 변경)",
         f"- 실행: {s['run']}", ""]

    L += ["## 1. 재실행 일치 (raw를 같은 설정으로 다시 학습)", "",
          "| 모델 | 예측이 다른 valid 행 | 놓침 합계 (1차 → 재실행) | 정상 오탐 (1차 → 재실행) |", "| --- | --- | --- | --- |"]
    for m, f in s["full_train"].items():
        a, b = f["summary"][RAW], f["refit_summary"]
        L.append(f"| {m} | {f['refit_diff_rows']:,} | {a['missed_total']:,} → {b['missed_total']:,} | "
                 f"{a['normal_false_alarms']:,} → {b['normal_false_alarms']:,} |")

    L += ["", "## 2. McNemar 검정 (같은 valid 행, 전체 train 학습)", "",
          "| 모델 | 대상 | 행 수 | raw만 틀림 | 후보만 틀림 | 순개선 | p값 |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for m, f in s["full_train"].items():
        for k, label in (("all", "전체"), ("attacks", "공격"), ("normal", "정상")):
            t = f["mcnemar"][k]
            L.append(f"| {m} | {label} | {t['rows']:,} | {t['raw_only_wrong']:,} | {t['cand_only_wrong']:,} | "
                     f"{t['net_fixed']:+,} | {_fmt_p(t['p_value'])} |")

    L += ["", "## 3. 정상 오탐 분해", "",
          "| 모델 | raw 오탐 (예측 클래스) | 후보 오탐 (예측 클래스) | raw 오탐 중 후보가 맞힘 | 후보에서 새로 생긴 오탐 |",
          "| --- | --- | --- | --- | --- |"]
    for m, f in s["full_train"].items():
        n = f["normal_false_alarms"]
        L.append(f"| {m} | {n['raw']['total']:,} {n['raw']['as'] or ''} | {n['cand']['total']:,} {n['cand']['as'] or ''} | "
                 f"{n['raw_fp_fixed_by_cand']:,} | {n['new_fp_in_cand']:,} |")

    L += ["", "## 4. 파생 특성 중요도 (후보 모델)", "",
          "| 모델 | 기준 | 파생 5개 비중 | " + " | ".join(DIRECTION_FEATURES) + " |",
          "|" + " --- |" * (3 + len(DIRECTION_FEATURES))]
    for m, f in s["full_train"].items():
        d = f["derived_importance"]
        cells = [f"{d['features'][x]['share']:.2%} (#{d['features'][x]['rank']})" for x in DIRECTION_FEATURES]
        L.append(f"| {m} | {d['kind']} | {d['derived_share']:.2%} | " + " | ".join(cells) + " |")
    for m, f in s["full_train"].items():
        L.append(f"- {m} 상위 10개: {', '.join(f['derived_importance']['top10'])}")

    L += ["", "## 5. train 재표본 반복 (놓친 건수 변화 = 후보 − raw, 음수가 개선)", "",
          "| 모델 | 반복 | seed | raw 놓침 | 후보 놓침 | 변화 | " + " | ".join(ATTACKS) + " | 정상 오탐 변화 |",
          "|" + " --- |" * (7 + len(ATTACKS))]
    for m, r in s["resample"].items():
        for x in r["rows"]:
            d = [x[CAND]["missed"][a] - x[RAW]["missed"][a] for a in ATTACKS]
            L.append(f"| {m} | {x['repeat']} | {x['seed']} | {x[RAW]['missed_total']:,} | {x[CAND]['missed_total']:,} | "
                     f"{x['delta_missed_total']:+,} | " + " | ".join(f"{v:+,}" for v in d) +
                     f" | {x['delta_normal_fp']:+,} |")
    for m, r in s["resample"].items():
        t, fp = r["missed_total"], r["normal_fp"]
        sd = f", 표준편차 {t['sd']:.1f}" if t.get("sd") is not None else ""
        L.append(f"- {m}: 놓침 변화 평균 {t['mean']:+.1f}{sd} (범위 {t['min']:+,} ~ {t['max']:+,}), "
                 f"개선 {t['improved']}/{t['n']}회 · 악화 {t['worse']}/{t['n']}회; "
                 f"정상 오탐 변화 평균 {fp['mean']:+.1f}")

    L += ["", "## 6. Flow 1건 시간 (raw·후보 번갈아 측정, ms)", "",
          "| 모델 | 전처리 | 전처리만 p50 / p95 | 전처리+추론 p50 / p95 |", "| --- | --- | --- | --- |"]
    for m, f in s["full_train"].items():
        for k in (RAW, CAND):
            lt = f["latency"][k]
            L.append(f"| {m} | {k} | {lt['preprocess']['p50_ms']:.3f} / {lt['preprocess']['p95_ms']:.3f} | "
                     f"{lt['end_to_end']['p50_ms']:.3f} / {lt['end_to_end']['p95_ms']:.3f} |")
    for m, f in s["full_train"].items():
        d = f["latency"]["derive_record_pure_python"]
        L.append(f"- {m}: 순수 Python `derive_record` (파생 5개만) p50 {d['p50_ms']:.4f} ms / p95 {d['p95_ms']:.4f} ms, "
                 f"측정 {f['latency']['n']}건")
        break
    L += ["", "> 전처리+추론 = Pipeline.predict_proba 1회 시간 (전처리만 시간과 따로 측정해 합산하지 않음).",
          "> Colab에서 실제로 실행한 출력만 결과로 기록한다. test는 최종 모델 평가 전까지 사용하지 않는다."]
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="raw vs myeonghyun_direction 비교 재검증 (split_v1 train/valid)")
    p.add_argument("--merged", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--models", default="dt,lgbm")
    p.add_argument("--model-params", default="{}", help="compare_direction.py와 같은 형식")
    p.add_argument("--repeats", type=int, default=3, help="train 재표본 반복 횟수")
    p.add_argument("--frac", type=float, default=0.5, help="재표본 때 train 클래스별 비율 (0~1]")
    p.add_argument("--latency-n", type=int, default=1000)
    args = p.parse_args(argv)
    if not 0 < args.frac <= 1:
        p.error("--frac은 0보다 크고 1 이하")

    out_dir = Path(args.out) / f"{datetime.now():%Y%m%d-%H%M}_명현_verify_direction"
    out_dir.mkdir(parents=True, exist_ok=False)
    data = cd.load_train_valid(args.merged, args.split)
    print(f"train {len(data['train']):,} / valid {len(data['valid']):,} "
          f"(test {data['info']['test_rows_excluded']:,}행 미사용)")

    import sklearn
    versions = {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__,
                "scikit-learn": sklearn.__version__}
    try:
        import lightgbm
        versions["lightgbm"] = lightgbm.__version__
    except ImportError:
        pass
    model_params = json.loads(args.model_params)
    models = [m for m in args.models.split(",") if m]
    res = run(data["train"], data["valid"], models, model_params, args.repeats, args.frac, args.latency_n)
    summary = {
        "run": {"commit": cd._git_commit(), "seed": cd.SEED, "versions": versions, "machine": platform.platform(),
                "split_md5": cd._md5(Path(args.split)), "created_at": f"{datetime.now():%Y-%m-%d %H:%M}"},
        "config": {"models": models, "model_params": model_params, "repeats": args.repeats, "frac": args.frac,
                   "latency_n": args.latency_n},
        "info": {**data["info"], "n_train": len(data["train"])},
        **res,
    }
    (out_dir / "results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    report = to_markdown(summary)
    (out_dir / "report.md").write_text(report, encoding="utf-8")
    print(report)
    print("저장 위치:", out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
