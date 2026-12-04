"""Summarize replayed Flow windows for the monitoring banner."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class WindowStatus:
    status: str
    window_count: int
    suspect_count: int
    suspect_ratio: float
    representative_type: str | None
    consecutive_windows: int
    start_replay_order: int | None
    duration_seconds: float | None
    mean_attack_score: float | None


def _timestamp_span(history: pd.DataFrame) -> float | None:
    """Return a capture-time span only if every timestamp supports comparison."""
    if "timestamp" not in history:
        return None
    timestamps = history["timestamp"].astype("string").str.strip()
    if timestamps.isna().any() or timestamps.eq("").any():
        return None
    zoned = timestamps.str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", case=False)
    if zoned.any() and not zoned.all():
        return None
    parsed = pd.to_datetime(timestamps, format="mixed", errors="coerce", utc=True)
    if parsed.isna().any() or not parsed.is_monotonic_increasing:
        return None
    return (parsed.iloc[-1] - parsed.iloc[0]).total_seconds()


def window_status(
    history: pd.DataFrame,
    window: int = 10,
    focus_percent: float = 60,
    min_windows: int = 3,
) -> WindowStatus:
    """Summarize the end of a replay-order history with current risk labels.

    Only complete windows participate in the concentration streak. Its start is
    the Flow that completed the first qualifying window of the current streak.
    The capture-time span, when available, is between streak endpoints.
    """
    if window < 1 or min_windows < 1 or not 0 < focus_percent <= 100:
        raise ValueError("집계 구간과 연속 기준은 1 이상, 집중 비율은 0% 초과 100% 이하여야 해요.")
    if history.empty:
        return WindowStatus("의심 없음", 0, 0, 0.0, None, 0, None, None, None)

    suspected = history["현재 판정"].eq("공격 의심").fillna(False)
    tail = history.tail(window)
    suspect_count = int(suspected.tail(window).sum())
    attack_types = tail.loc[suspected.tail(window), "예측 유형"].dropna()
    attack_types = attack_types[~attack_types.isin(("정상", "Normal"))]
    # Reverse replay order so ties go to the most recent candidate.
    counts = attack_types.iloc[::-1].value_counts(sort=False)
    representative = None if counts.empty else str(counts.idxmax())

    totals = suspected.rolling(window, min_periods=window).sum()
    qualifies = totals.mul(100).ge(focus_percent * window).to_numpy(dtype=bool)
    gaps = np.flatnonzero(~qualifies)
    streak_start = int(gaps[-1]) + 1 if gaps.size else 0
    streak_length = len(history) - streak_start
    active = history.iloc[streak_start:]

    status = "의심 관찰" if suspect_count else "의심 없음"
    if streak_length >= min_windows:
        status = "의심 집중"

    mean_score = tail["공격 점수"].mean()
    return WindowStatus(
        status=status,
        window_count=len(tail),
        suspect_count=suspect_count,
        suspect_ratio=suspect_count / len(tail),
        representative_type=representative,
        consecutive_windows=streak_length,
        start_replay_order=int(active["replay_order"].iloc[0]) if streak_length else None,
        duration_seconds=_timestamp_span(active) if streak_length else None,
        mean_attack_score=None if pd.isna(mean_score) else float(mean_score),
    )
