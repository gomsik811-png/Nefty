"""Share recent Flow window calculations between the chart and status banner."""

from collections import Counter
from dataclasses import dataclass
from math import isfinite

import numpy as np
import pandas as pd


TREND_WINDOW = 10
ACTIVE_ATTACK_RATIO = 0.50


@dataclass(frozen=True)
class WindowStatus:
    state: str
    count: int
    suspect_count: int
    suspect_ratio: float
    representative_type: str | None
    streak_count: int
    streak_start_replay_order: int | None
    duration_seconds: float
    mean_attack_score: float | None


def _suspected(history: pd.DataFrame) -> pd.Series:
    return history["현재 판정"].eq("공격 의심").fillna(False)


def _rolling_metrics(suspected: pd.Series) -> dict[str, pd.Series]:
    recent = suspected.astype(int).rolling(TREND_WINDOW, min_periods=1)
    counts = recent.count().astype(int)
    suspects = recent.sum().astype(int)
    return {
        "공격 의심 비율": suspects / counts,
        "집계 대상": counts,
        "공격 의심 건수": suspects,
    }


def recent_alerts(history: pd.DataFrame) -> pd.DataFrame:
    """Attach the chart metrics for the last ten available Flows at each row."""
    return history.assign(**_rolling_metrics(_suspected(history)))


def window_status(
    history: pd.DataFrame, *, replay_interval_seconds: float = 1.0
) -> WindowStatus:
    """Summarize risk at the last row of replay-order history.

    The status is normal while fewer than ten Flows are available. A full
    window qualifies at 50%, including exactly five suspected Flows. The
    duration counts replay steps from the first qualifying Flow, using the
    configured replay interval as virtual time.
    """
    if not isfinite(replay_interval_seconds) or replay_interval_seconds <= 0:
        raise ValueError("재생 간격은 0초보다 큰 유한한 값이어야 해요.")
    if history.empty:
        return WindowStatus("정상", 0, 0, 0.0, None, 0, None, 0.0, None)

    suspected = _suspected(history)
    metrics = _rolling_metrics(suspected)
    ratios = metrics["공격 의심 비율"]
    counts = metrics["집계 대상"]
    qualifies = counts.eq(TREND_WINDOW) & ratios.ge(ACTIVE_ATTACK_RATIO)

    state = "정상"
    streak_count = 0
    start_replay_order = None
    if qualifies.iat[-1]:
        state = "공격 진행 중"
        streak_start = int(np.flatnonzero(~qualifies.to_numpy())[-1]) + 1
        streak_count = len(history) - streak_start
        start_replay_order = int(history["replay_order"].iat[streak_start])

    tail = history.tail(TREND_WINDOW)
    attack_types = tail.loc[suspected.tail(TREND_WINDOW), "예측 유형"].dropna()
    attack_types = attack_types[~attack_types.isin(("정상", "Normal", "Benign"))]
    # Count in reverse order so equally frequent types favor the latest Flow.
    ranked_types = Counter(attack_types.iloc[::-1]).most_common(1)
    mean_score = tail["공격 점수"].mean()
    return WindowStatus(
        state=state,
        count=int(counts.iat[-1]),
        suspect_count=int(metrics["공격 의심 건수"].iat[-1]),
        suspect_ratio=float(ratios.iat[-1]),
        representative_type=str(ranked_types[0][0]) if ranked_types else None,
        streak_count=streak_count,
        streak_start_replay_order=start_replay_order,
        duration_seconds=streak_count * replay_interval_seconds,
        mean_attack_score=None if pd.isna(mean_score) else float(mean_score),
    )
