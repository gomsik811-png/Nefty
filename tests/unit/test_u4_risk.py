"""U4 risk_status·window_status: 경계값에서 판정과 구간 상태가 맞는가."""

import pandas as pd

from app import risk_status
from monitoring import window_status


def test_u4a_boundaries_at_threshold_70():
    scores = pd.Series([0.70, 0.6999, 0.40, 0.3999])
    assert risk_status(scores, 70).tolist() == ["공격 의심", "주의", "주의", "정상"]


def test_u4b_threshold_90_turns_085_into_warning():
    assert risk_status(pd.Series([0.85]), 90).tolist() == ["주의"]


def history(suspect_marks, types=None) -> pd.DataFrame:
    """판정 기록. 1이면 공격 의심, 0이면 정상."""
    types = types or ["DDoS" if mark else "정상" for mark in suspect_marks]
    return pd.DataFrame({
        "현재 판정": ["공격 의심" if mark else "정상" for mark in suspect_marks],
        "예측 유형": types,
        "공격 점수": [0.9 if mark else 0.1 for mark in suspect_marks],
        "replay_order": range(1, len(suspect_marks) + 1),
    })


def test_u4c_window_needs_10_flows_and_5_suspects():
    assert window_status(history([1] * 9)).state == "정상"
    assert window_status(history([1] * 5 + [0] * 5)).state == "공격 진행 중"
    assert window_status(history([1] * 4 + [0] * 6)).state == "정상"

    empty = window_status(history([]))
    assert empty.state == "정상"
    assert empty.count == 0


def test_u4d_tie_goes_to_latest_type():
    marks = [1, 1, 1, 1, 1, 1, 0, 0, 0, 0]
    types = ["DDoS", "DoS", "DDoS", "DoS", "DDoS", "DoS", "정상", "정상", "정상", "정상"]
    status = window_status(history(marks, types))
    assert status.suspect_count == 6
    assert status.representative_type == "DoS"
