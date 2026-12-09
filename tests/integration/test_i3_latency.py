"""I3 단건 추론 시간과 안정성 (0746).

시연 CSV 100건을 1건씩 FlowModel.predict로 3바퀴 = 300회 부른다. 첫 요청은 모델이
처음 데워지는 시간이라 뺀다. 이 측정을 3번 하고 p95의 가운데 값으로 판정한다.
시간은 predict가 직접 재는 값(inference_ms, 서버 안 측정)을 쓴다.
"""

import platform

import numpy as np
import pytest

from conftest import ARTIFACTS_0746, DEMO_CSV, RUN_0746
from inference import FlowModel, read_flows

LAPS = 3
MEASUREMENTS = 3
P95_LIMIT_MS = 50.0


@pytest.fixture(scope="module")
def model():
    return FlowModel.load(ARTIFACTS_0746, expected_run_id=RUN_0746, expected_split="split_v2")


def measure(model, flows) -> tuple[list[float], int]:
    times, errors = [], 0
    for _ in range(LAPS):
        for i in range(len(flows)):
            try:
                model.predict(flows.iloc[[i]], inference_ms=times)
            except Exception:
                errors += 1
    return times[1:], errors


def test_i3_single_flow_p95_under_50ms(model):
    flows = read_flows(DEMO_CSV, model.features)
    runs = [measure(model, flows) for _ in range(MEASUREMENTS)]

    errors = sum(e for _, e in runs)
    p50s = [float(np.percentile(t, 50)) for t, _ in runs]
    p95s = [float(np.percentile(t, 95)) for t, _ in runs]
    middle = int(np.argsort(p95s)[len(p95s) // 2])
    print(f"\nI3 {platform.processor() or platform.machine()} · 측정 {MEASUREMENTS}회 × {LAPS * len(flows)}건")
    for n, (p50, p95) in enumerate(zip(p50s, p95s), 1):
        print(f"  {n}회: p50 {p50:.2f}ms, p95 {p95:.2f}ms")
    print(f"  판정값(가운데): p50 {p50s[middle]:.2f}ms, p95 {p95s[middle]:.2f}ms, 오류 {errors}건")

    assert errors == 0
    assert all(len(t) == LAPS * len(flows) - 1 for t, _ in runs)
    assert p95s[middle] <= P95_LIMIT_MS
