"""I2 노트북 test 예측과 서비스 예측 일치.

기준 기록 reference/test_predictions_{0746,0753}.csv는 Colab에서 학습 노트북 경로
(read_labeled → transform → predict_proba)로 만든 점수다. 서비스 경로
(read_flows → FlowModel.predict)로 같은 행을 예측해 비교한다.
"""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from conftest import REPO
from dataset import CLASSES
from inference import LABEL_NAMES, MODEL_PROFILES, SCORE_COLUMNS, FlowModel, read_flows

TOLERANCE = 1e-5
LABEL_OF = {name: label for label, name in LABEL_NAMES.items()}   # 화면 이름 → 영문 라벨


@pytest.mark.parametrize("key, profile_name", [("0746", "split_v2"), ("0753", "split_v3")])
def test_i2_service_scores_match_reference(key, profile_name):
    profile = MODEL_PROFILES[profile_name]
    ref = pd.read_csv(REPO / "reference" / f"test_predictions_{key}.csv")
    meta = json.loads((REPO / "reference" / f"test_predictions_{key}.json").read_text(encoding="utf-8"))

    # 기준 기록이 지금 저장소의 모델로 만든 것인지 먼저 확인한다.
    assert meta["run_id"] == profile.run_id
    model_hash = hashlib.sha256((profile.model_directory / "model.joblib").read_bytes()).hexdigest()
    assert meta["model_sha256"] == model_hash, "모델 파일이 바뀌었다. 기준 기록을 다시 만들어야 한다"

    model = FlowModel.load(profile.model_directory, expected_run_id=profile.run_id,
                           expected_split=profile.split_version)
    service = model.predict(read_flows(profile.sample_path, model.features))

    assert service["replay_order"].tolist() == ref["replay_order"].tolist()
    diff = np.abs(service[SCORE_COLUMNS].to_numpy() - ref[[f"score_{c}" for c in CLASSES]].to_numpy())
    over = int((diff.max(axis=1) > TOLERANCE).sum())
    changed = int((service["예측 유형"].map(LABEL_OF) != ref["predicted"]).sum())
    print(f"\nI2 {key}: {len(ref)}건, 최대 차이 {diff.max():.2e}, 1e-5 초과 {over}건, 예측 유형 변경 {changed}건")

    assert over == 0
    assert changed == 0
