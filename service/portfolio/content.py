"""Read the project introduction content, the recorded replay summary and the feature correlation.

This module uses only the standard library so the introduction page opens
without the model files, the demo CSV or the shared ``src`` package.
"""

import json
from pathlib import Path

PORTFOLIO_ROOT = Path(__file__).resolve().parent
CONTENT_PATH = PORTFOLIO_ROOT / "content.json"
DEMO_SUMMARY_PATH = PORTFOLIO_ROOT / "demo_summary.json"
FEATURE_CORRELATION_PATH = PORTFOLIO_ROOT / "feature_correlation.json"
ARCHITECTURE_PATH = PORTFOLIO_ROOT / "architecture.png"
STYLE_PATH = PORTFOLIO_ROOT / "portfolio.css"

NORMAL_STATE = "정상"
ATTACK_STATE = "공격 진행 중"
WARMUP_STATE = "정상 · 집계 준비"
WINDOW_STATES = (NORMAL_STATE, ATTACK_STATE)


def load_content(path: Path | None = None) -> dict:
    return json.loads((path or CONTENT_PATH).read_text(encoding="utf-8"))


def validate_demo_summary(summary: dict) -> None:
    """Raise ValueError when the summary cannot drive the replay strip."""
    for name in ("generated_by", "source", "scenario", "model_run_id"):
        if not isinstance(summary[name], str) or not summary[name]:
            raise ValueError(f"{name}은 비어 있지 않은 문자열이어야 해요.")
    if not isinstance(summary["threshold_percent"], int):
        raise ValueError("threshold_percent는 정수여야 해요.")
    total = summary["total"]
    window = summary["window"]
    if not isinstance(total, int) or total < 1:
        raise ValueError("total은 1 이상의 정수여야 해요.")
    if not isinstance(window, int) or window < 1:
        raise ValueError("window는 1 이상의 정수여야 해요.")
    for name in ("suspect_count", "labelled", "type_match"):
        value = summary[name]
        if not isinstance(value, int) or not 0 <= value <= total:
            raise ValueError(f"{name}은 0 이상 {total} 이하의 정수여야 해요.")
    if summary["type_match"] > summary["labelled"]:
        raise ValueError("type_match는 labelled보다 클 수 없어요.")
    transitions = summary["transitions"]
    if not transitions or transitions[0]["position"] != 1:
        raise ValueError("상태 전환은 1번째 Flow부터 기록해야 해요.")
    previous_position, previous_state = 0, None
    for change in transitions:
        position, state = change["position"], change["state"]
        if not isinstance(position, int) or not previous_position < position <= total:
            raise ValueError("상태 전환 위치는 증가하는 1 이상 total 이하의 정수여야 해요.")
        if state not in WINDOW_STATES or state == previous_state:
            raise ValueError(f"상태 전환은 {', '.join(WINDOW_STATES)} 사이에서만 바뀌어야 해요.")
        if not isinstance(change["replay_order"], int):
            raise ValueError("replay_order는 정수여야 해요.")
        previous_position, previous_state = position, state


def load_demo_summary(path: Path | None = None) -> dict | None:
    """Return the replay summary, or None when the file is missing or malformed."""
    try:
        summary = json.loads((path or DEMO_SUMMARY_PATH).read_text(encoding="utf-8"))
        validate_demo_summary(summary)
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return summary


def validate_feature_correlation(result: dict) -> None:
    """Raise ValueError when the Colab correlation output cannot fill the key-columns slide."""
    if not isinstance(result["source"], str) or not result["source"]:
        raise ValueError("source는 비어 있지 않은 문자열이어야 해요.")
    if not isinstance(result["rows"], int) or result["rows"] < 1:
        raise ValueError("rows는 1 이상의 정수여야 해요.")
    classes = result["classes"]
    features = result["features"]
    if not features:
        raise ValueError("features가 비어 있어요.")
    for row in features:
        if not isinstance(row["feature"], str):
            raise ValueError("feature 이름은 문자열이어야 해요.")
        for key in ("eta", "r_attack"):
            value = row[key]
            if value is not None and not (isinstance(value, (int, float)) and -1 <= value <= 1):
                raise ValueError(f"{key}는 -1 이상 1 이하의 수이거나 null이어야 해요.")
        if set(row["by_type"]) != set(classes):
            raise ValueError("by_type에는 classes의 유형이 모두 있어야 해요.")


def load_feature_correlation(path: Path | None = None) -> dict | None:
    """Return the Colab correlation output, or None when it is missing or malformed."""
    try:
        result = json.loads((path or FEATURE_CORRELATION_PATH).read_text(encoding="utf-8"))
        validate_feature_correlation(result)
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return result


def top_features(result: dict, count: int) -> list[dict]:
    """Return the strongest features by eta, skipping constant columns."""
    ranked = [row for row in result["features"] if row["eta"] is not None]
    return sorted(ranked, key=lambda row: row["eta"], reverse=True)[:count]


def state_timeline(summary: dict) -> list[str]:
    """Return the displayed window state for each replay position, in order.

    The dashboard reports normal until ten Flows are available, so those first
    positions are shown as a warm-up phase of the normal state.
    """
    changes = {change["position"]: change["state"] for change in summary["transitions"]}
    states, current = [], NORMAL_STATE
    for position in range(1, summary["total"] + 1):
        current = changes.get(position, current)
        warming_up = position < summary["window"] and current == NORMAL_STATE
        states.append(WARMUP_STATE if warming_up else current)
    return states


def state_segments(summary: dict) -> list[tuple[int, int, str]]:
    """Group consecutive positions that share a displayed state."""
    segments = []
    for position, state in enumerate(state_timeline(summary), start=1):
        if segments and segments[-1][2] == state:
            segments[-1] = (segments[-1][0], position, state)
        else:
            segments.append((position, position, state))
    return segments


def transition_text(summary: dict) -> str:
    return " → ".join(f"#{change['replay_order']} {change['state']}" for change in summary["transitions"])


def attack_ranges(summary: dict) -> list[tuple[int, int]]:
    """Return replay-order ranges shown as an attack in progress."""
    orders = {change["position"]: change["replay_order"] for change in summary["transitions"]}
    ranges = []
    for start, end, state in state_segments(summary):
        if state == ATTACK_STATE:
            first = orders.get(start, start)
            ranges.append((first, first + end - start))
    return ranges
