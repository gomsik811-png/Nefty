"""U3 FlowModel.load: 다른 모델·분할·전처리 명세를 섞으면 거절하는가."""

import json
import shutil

import pytest

import inference
from conftest import ARTIFACTS_0746, ARTIFACTS_0753, RUN_0746, RUN_0753
from inference import FlowModel

BUNDLE = ("run_info.json", "preprocess.json", "model.joblib")


@pytest.fixture
def bundle_copy(tmp_path):
    """0746 묶음을 임시 폴더에 복사하고, preprocess.json을 고칠 함수를 돌려준다."""
    for name in BUNDLE:
        shutil.copy(ARTIFACTS_0746 / name, tmp_path / name)

    def edit(change):
        path = tmp_path / "preprocess.json"
        prep = json.loads(path.read_text(encoding="utf-8"))
        change(prep)
        path.write_text(json.dumps(prep, ensure_ascii=False), encoding="utf-8")
        return tmp_path

    return edit


@pytest.mark.parametrize("directory, run_id, split", [
    (ARTIFACTS_0746, RUN_0746, "split_v2"),
    (ARTIFACTS_0753, RUN_0753, "split_v3"),
], ids=["0746", "0753"])
def test_u3a_matching_bundle_loads(directory, run_id, split):
    model = FlowModel.load(directory, expected_run_id=run_id, expected_split=split)
    assert len(model.features) == 69
    assert model.estimator.classes_.tolist() == [0, 1, 2, 3, 4]


def test_u3b_wrong_split_is_rejected():
    with pytest.raises(ValueError, match="필요한 데이터 분할은 split_v2"):
        FlowModel.load(ARTIFACTS_0753, expected_run_id=RUN_0753, expected_split="split_v2")


def test_u3c_wrong_run_id_is_rejected():
    with pytest.raises(ValueError, match="필요한 학습 결과는"):
        FlowModel.load(ARTIFACTS_0746, expected_run_id=RUN_0753, expected_split="split_v2")


def test_u3d_class_order_is_rejected_before_reading_model(bundle_copy, monkeypatch):
    def swap_classes(prep):
        prep["classes"][1], prep["classes"][2] = prep["classes"][2], prep["classes"][1]
    directory = bundle_copy(swap_classes)

    def must_not_load(*args, **kwargs):
        raise AssertionError("전처리 명세가 틀렸는데 모델 파일을 읽었다")
    monkeypatch.setattr(inference.joblib, "load", must_not_load)

    with pytest.raises(ValueError, match="raw · 69개 특성 · 5개 클래스 순서"):
        FlowModel.load(directory, expected_run_id=RUN_0746, expected_split="split_v2")


def test_u3e_feature_order_mismatch_with_model_is_rejected(bundle_copy):
    def swap_first_two(prep):
        prep["features"][0], prep["features"][1] = prep["features"][1], prep["features"][0]
    directory = bundle_copy(swap_first_two)

    with pytest.raises(ValueError, match="클래스 또는 입력 컬럼이 일치하지 않아요"):
        FlowModel.load(directory, expected_run_id=RUN_0746, expected_split="split_v2")
