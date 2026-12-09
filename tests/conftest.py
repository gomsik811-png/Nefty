"""테스트 공통 준비: src·service 모듈 경로와 자주 쓰는 입력."""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
SERVICE = REPO / "service"
sys.path[:0] = [str(REPO / "src"), str(SERVICE)]

ARTIFACTS_0746 = SERVICE / "artifacts"
ARTIFACTS_0753 = SERVICE / "artifacts" / "split_v3"
RUN_0746 = "20261202-0746_승민_lgbm_raw"
RUN_0753 = "20261204-0753_현우_lgbm_raw"
DEMO_CSV = SERVICE / "split_v2_test_demo_sequence.csv"


@pytest.fixture(scope="session")
def prep_0746() -> dict:
    return json.loads((ARTIFACTS_0746 / "preprocess.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def features(prep_0746) -> list[str]:
    return prep_0746["features"]


@pytest.fixture(scope="session")
def demo_frame() -> pd.DataFrame:
    """시연 CSV 100건 (split_v2 test)."""
    return pd.read_csv(DEMO_CSV, encoding="utf-8-sig")
