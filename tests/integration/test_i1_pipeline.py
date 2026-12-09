"""I1 CSV 입력 → 판정 → 구간 상태 흐름 (0746).

화면과 같은 순서로 부른다: session_csv_source → read_flows → FlowModel.predict(1건씩)
→ risk_status(70%) → window_status. Flow가 하나 들어올 때마다 구간 상태를 다시 계산해
상태가 바뀐 순번을 모은다.
"""

import pandas as pd
import pytest

from app import BASELINE_THRESHOLD, risk_status
from conftest import ARTIFACTS_0746, DEMO_CSV, RUN_0746
from csv_picker import session_csv_source
from inference import FlowModel, read_flows
from monitoring import window_status

EXPECTED_TRANSITIONS = [(1, "정상"), (12, "공격 진행 중"), (53, "정상"), (58, "공격 진행 중"), (99, "정상")]


@pytest.fixture(scope="module")
def model():
    return FlowModel.load(ARTIFACTS_0746, expected_run_id=RUN_0746, expected_split="split_v2")


def run_pipeline(model, name: str, text: str) -> tuple[pd.DataFrame, list[tuple[int, str]]]:
    source, _ = session_csv_source({"name": name, "text": text})
    flows = read_flows(source, model.features)

    history = pd.concat([model.predict(flows.iloc[[i]]) for i in range(len(flows))], ignore_index=True)
    history["현재 판정"] = risk_status(history["공격 점수"], BASELINE_THRESHOLD)

    transitions, previous = [], None
    for end in range(1, len(history) + 1):
        state = window_status(history.iloc[:end]).state
        if state != previous:
            transitions.append((int(history["replay_order"].iat[end - 1]), state))
            previous = state
    return history, transitions


def test_i1_demo_csv_flows_through_to_window_status(model):
    text = DEMO_CSV.read_text(encoding="utf-8")

    # ① 정상 CSV 100건
    history, transitions = run_pipeline(model, DEMO_CSV.name, text)
    assert len(history) == 100
    assert history["현재 판정"].eq("공격 의심").sum() == 80
    assert transitions == EXPECTED_TRANSITIONS

    # ② Rate 열을 뺀 CSV: 이유를 알려 주며 거절하고 멈추지 않는다
    broken = pd.read_csv(DEMO_CSV, encoding="utf-8-sig").drop(columns=["Rate"]).to_csv(index=False)
    with pytest.raises(ValueError, match="필수 특성"):
        run_pipeline(model, "no_rate.csv", broken)

    # ③ 오류 뒤에 다시 ①을 넣으면 같은 결과
    again, again_transitions = run_pipeline(model, DEMO_CSV.name, text)
    assert again_transitions == transitions
    pd.testing.assert_frame_equal(
        again.drop(columns=["분석 시각"]), history.drop(columns=["분석 시각"]))
