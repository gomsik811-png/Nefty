import io
import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from app import BASELINE_THRESHOLD, LIVE_SOURCE, history_csv, risk_status, summarize
from inference import (
    BATCH_AVERAGE_TIMING,
    ENDPOINT_LABELS,
    INFERENCE_TIME_COLUMN,
    INFERENCE_TIME_KIND_COLUMN,
    SCORE_COLUMNS,
    SINGLE_FLOW_TIMING,
    FlowModel,
    get_model_profile,
    read_flows,
)


class ModelProfileTests(unittest.TestCase):
    def test_default_remains_the_official_run(self):
        with patch.dict(os.environ, {}, clear=True):
            profile = get_model_profile()
        self.assertEqual(profile.run_id, "20261202-0746_승민_lgbm_raw")
        self.assertEqual(profile.split_version, "split_v2")
        self.assertEqual(profile.model_directory.name, "artifacts")
        self.assertEqual(profile.sample_path.name, "split_v2_test_demo_sequence.csv")

    def test_opt_in_uses_separate_comparison_artifacts_and_sample(self):
        with patch.dict(os.environ, {"NEFTY_MODEL_PROFILE": "split_v3"}):
            profile = get_model_profile()
        self.assertEqual(profile.run_id, "20261204-0753_현우_lgbm_raw")
        self.assertEqual(profile.split_version, "split_v3")
        self.assertEqual(profile.model_directory.parts[-2:], ("artifacts", "split_v3"))
        self.assertEqual(profile.sample_path.name, "split_v3_test_replay_sample.csv")

    def test_unknown_profile_does_not_fall_back_to_the_official_model(self):
        with patch.dict(os.environ, {"NEFTY_MODEL_PROFILE": "unknown"}):
            with self.assertRaisesRegex(ValueError, "NEFTY_MODEL_PROFILE.*split_v2.*split_v3.*unknown"):
                get_model_profile()

    @patch("inference.joblib.load")
    def test_wrong_split_is_rejected_before_reading_the_estimator(self, deserialize):
        info = {"run_id": "approved", "split_version": "split_v2"}
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / "run_info.json").write_text(json.dumps(info), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "split_v3.*split_v2"):
                FlowModel.load(directory, expected_run_id="approved", expected_split="split_v3")

        deserialize.assert_not_called()


class LiveSourceTests(unittest.TestCase):
    def test_live_source_follows_the_recorded_scenario_with_both_models(self):
        for name in ("split_v3", "split_v2"):
            with self.subTest(profile=name), patch.dict(os.environ, {"NEFTY_MODEL_PROFILE": name}):
                profile = get_model_profile()
                model = FlowModel.load(profile.model_directory, expected_run_id=profile.run_id,
                                       expected_split=profile.split_version)
                result = model.predict(read_flows(LIVE_SOURCE, model.features))
                status = pd.Series(risk_status(result["공격 점수"], BASELINE_THRESHOLD))
                self.assertEqual(len(result), 60)
                self.assertEqual(status.value_counts().to_dict(), {"공격 의심": 40, "정상": 20})
                self.assertEqual(int(result["예측 유형"].eq(result["실제 유형"]).sum()), 58)


class DashboardInputTests(unittest.TestCase):
    features = ["Duration", "Number"]

    def read(self, csv_text):
        return read_flows(io.BytesIO(csv_text.encode("utf-8")), self.features)

    def test_endpoints_are_optional_and_never_reach_the_estimator(self):
        supplied = self.read(
            "Duration,Number,src_ip,dst_ip,target_server,unknown\n"
            "1,3, 192.0.2.10 , ,store.example,ignored\n"
        )
        minimal = self.read("Duration,Number\n1,3\n")
        estimator = Mock()
        estimator.predict_proba.return_value = np.array([[0.1, 0.5, 0.2, 0.1, 0.1]])
        model = FlowModel(estimator, {"features": self.features}, {})
        timings = []
        with_meta = model.predict(supplied, inference_ms=timings)
        without_meta = model.predict(minimal)

        model_input = estimator.predict_proba.call_args_list[0].args[0]
        self.assertEqual(list(model_input.columns), self.features)
        pd.testing.assert_frame_equal(with_meta[SCORE_COLUMNS], without_meta[SCORE_COLUMNS])
        self.assertEqual(with_meta.at[0, "src_ip"], "192.0.2.10")
        self.assertTrue(pd.isna(with_meta.at[0, "dst_ip"]))
        self.assertEqual(with_meta.at[0, "target_server"], "store.example")
        self.assertFalse(without_meta.columns.isin(ENDPOINT_LABELS).any())
        self.assertEqual(len(timings), 1)
        self.assertGreaterEqual(timings[0], 0)
        self.assertEqual(with_meta.at[0, INFERENCE_TIME_COLUMN], timings[0])
        self.assertEqual(with_meta.at[0, INFERENCE_TIME_KIND_COLUMN], SINGLE_FLOW_TIMING)
        self.assertNotIn(INFERENCE_TIME_COLUMN, without_meta.columns)

    def test_batch_time_includes_preprocessing_and_is_marked_as_an_average(self):
        flows = self.read("Duration,Number\n1,3\n2,7\n")
        estimator = Mock()
        model = FlowModel(estimator, {"features": self.features}, {})
        events = []
        timings = []
        clock = iter([1.0, 1.125])

        def read_clock():
            events.append("clock")
            return next(clock)

        def transform(batch, preprocess):
            events.append("transform")
            return batch[preprocess["features"]]

        def predict_proba(*args, **kwargs):
            events.append("predict")
            return np.array([[0.1, 0.5, 0.2, 0.1, 0.1], [0.8, 0.05, 0.05, 0.05, 0.05]])

        estimator.predict_proba.side_effect = predict_proba
        with patch("inference.perf_counter", side_effect=read_clock), patch("inference.transform", side_effect=transform):
            result = model.predict(flows, inference_ms=timings)

        self.assertEqual(events, ["clock", "transform", "predict", "clock"])
        self.assertEqual(timings, [125.0])
        self.assertEqual(result[INFERENCE_TIME_COLUMN].tolist(), [62.5, 62.5])
        self.assertEqual(result[INFERENCE_TIME_KIND_COLUMN].tolist(), [BATCH_AVERAGE_TIMING] * 2)
        self.assertEqual(result["예측 유형"].tolist(), ["DDoS", "정상"])

    @patch("inference.joblib.load")
    def test_load_rejects_the_wrong_run_before_reading_the_estimator(self, deserialize):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / "run_info.json").write_text(json.dumps({"run_id": "old"}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "approved.*old"):
                FlowModel.load(directory, expected_run_id="approved")

        deserialize.assert_not_called()

    def test_unlabeled_summary_includes_only_predicted_counts(self):
        history = pd.DataFrame({"실제 유형": [pd.NA, pd.NA], "예측 유형": ["정상", "DoS"]})
        result = summarize(history)

        self.assertEqual(list(result.columns), ["유형", "예측 건수"])
        self.assertEqual(result["예측 건수"].sum(), 2)

    def test_mixed_labels_do_not_change_prediction_totals(self):
        history = pd.DataFrame({"실제 유형": [pd.NA, "DoS", "DDoS"], "예측 유형": ["정상", "DoS", "DoS"]})
        result = summarize(history).set_index("유형")

        self.assertEqual(result["예측 건수"].sum(), 3)
        self.assertEqual(result["실제 건수"].sum(), 2)
        self.assertEqual(result.loc["DoS", "재현율"], 1)
        self.assertEqual(result.loc["DDoS", "재현율"], 0)

    def test_invalid_replay_order_reports_input_error(self):
        with self.assertRaisesRegex(ValueError, "재생 순번이 중복"):
            self.read("Duration,Number,replay_order\n1,3,1\n2,7,1\n")

    def test_csv_export_preserves_untrusted_metadata_as_text(self):
        history = pd.DataFrame({
            "timestamp": ["2026-12-04T13:00:00", "기록 없음"],
            "target_server": ["=1+1", "store.example"],
            "공격 점수": [0.25, 0.99],
        })
        output = history_csv(history)
        restored = pd.read_csv(io.BytesIO(output), encoding="utf-8-sig")

        self.assertTrue(output.startswith(b"\xef\xbb\xbf"))
        self.assertEqual(restored["target_server"].tolist(), ["'=1+1", "store.example"])
        self.assertEqual(restored["공격 점수"].tolist(), [0.25, 0.99])
        self.assertEqual(history.at[0, "target_server"], "=1+1")
