"""Replay a demo CSV with the dashboard's model and rules, then write demo_summary.json.

Run from ``service/`` with the shared ``src`` package on the path, after placing
the model files the dashboard uses (see README):

    PYTHONPATH="$PWD/../src" python -m portfolio.build_demo_summary nefty_shopping_mall_scenario.csv

Only counts and window state changes are written; no Flow rows are copied.
The window state is recomputed for every prefix, so use demo-sized CSVs.
"""

import argparse
import json
from datetime import date
from pathlib import Path

import pandas as pd

from app import BASELINE_THRESHOLD, risk_status
from inference import FlowModel, get_model_profile, read_flows
from monitoring import ACTIVE_ATTACK_RATIO, TREND_WINDOW, window_status
from portfolio.content import DEMO_SUMMARY_PATH, validate_demo_summary


def summarize_replay(history: pd.DataFrame, threshold: int = BASELINE_THRESHOLD) -> dict:
    """Count suspects and type matches and record each window state change in replay order."""
    history = history.reset_index(drop=True)
    history = history.assign(**{"현재 판정": risk_status(history["공격 점수"], threshold)})
    transitions, previous = [], None
    for stop in range(1, len(history) + 1):
        state = window_status(history.iloc[:stop]).state
        if state != previous:
            order = int(history["replay_order"].iat[stop - 1])
            transitions.append({"position": stop, "replay_order": order, "state": state})
            previous = state
    labelled = history["실제 유형"].notna()
    matched = history.loc[labelled, "실제 유형"].eq(history.loc[labelled, "예측 유형"])
    return {
        "threshold_percent": threshold,
        "window": TREND_WINDOW,
        "active_ratio": ACTIVE_ATTACK_RATIO,
        "total": len(history),
        "suspect_count": int(history["현재 판정"].eq("공격 의심").sum()),
        "labelled": int(labelled.sum()),
        "type_match": int(matched.sum()),
        "transitions": transitions,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="시연 CSV를 대시보드와 같은 규칙으로 분석해 소개 페이지 요약을 만듭니다.")
    parser.add_argument("csv", type=Path, help="재생할 Flow CSV")
    parser.add_argument("--output", type=Path, default=DEMO_SUMMARY_PATH, help="저장할 요약 JSON 경로")
    args = parser.parse_args(argv)

    profile = get_model_profile()
    model = FlowModel.load(
        profile.model_directory, expected_run_id=profile.run_id, expected_split=profile.split_version,
    )
    history = model.predict(read_flows(args.csv, model.features))
    summary = {
        "generated_by": "build_demo_summary.py",
        "source": f"build_demo_summary.py 실행 ({date.today().isoformat()}) · 대시보드와 같은 FlowModel·risk_status·window_status",
        "scenario": args.csv.name,
        "model_run_id": model.run["run_id"],
        "split_version": model.run["split_version"],
        **summarize_replay(history),
    }
    validate_demo_summary(summary)
    args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    changes = " → ".join(f"#{change['replay_order']} {change['state']}" for change in summary["transitions"])
    print(f"{args.output}: {summary['total']}건 · 공격 의심 {summary['suspect_count']}건 · {changes}")


if __name__ == "__main__":
    main()
