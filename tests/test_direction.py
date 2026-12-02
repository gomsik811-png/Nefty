"""방향 비대칭 파생 특성 테스트.

실행: PYTHONPATH=src python3 -m unittest discover -s tests -v
pandas·scikit-learn이 없으면 해당 테스트는 건너뛴다 (Colab에서는 전부 실행된다).
"""

import importlib.util
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

from nefty_prep import DIRECTION_FEATURES, DIRECTION_INPUTS, META_COLUMNS, RAW_FEATURES_V1, derive_record

HAS_SK = all(importlib.util.find_spec(m) for m in ("pandas", "numpy", "sklearn"))
HAS_LGBM = HAS_SK and importlib.util.find_spec("lightgbm") is not None
ROOT = Path(__file__).resolve().parents[1]

FLOOD = {"total_fwd_packets": 40, "total_bwd_packets": 0, "total_length_fwd_packets": 2400,
         "total_length_bwd_packets": 0, "fwd_packet_length_mean": 60, "bwd_packet_length_mean": 0,
         "fwd_iat_mean": 0.001, "bwd_iat_mean": 0}
BIG_UPLOAD = {"total_fwd_packets": 10, "total_bwd_packets": 10, "total_length_fwd_packets": 9000,
              "total_length_bwd_packets": 1000, "fwd_packet_length_mean": 900, "bwd_packet_length_mean": 100,
              "fwd_iat_mean": 0.01, "bwd_iat_mean": 0.01}


class ColumnsTest(unittest.TestCase):
    def test_raw_features_match_team_manifest(self):
        self.assertEqual(len(RAW_FEATURES_V1), 69)
        self.assertEqual(len(set(RAW_FEATURES_V1)), 69)

    def test_meta_never_in_inputs(self):
        self.assertFalse(META_COLUMNS & set(RAW_FEATURES_V1))
        for col in ("label", "label_v1", "source_file", "replay_order", "timestamp"):
            self.assertIn(col, META_COLUMNS)

    def test_direction_inputs_are_raw_features(self):
        self.assertTrue(set(DIRECTION_INPUTS) <= set(RAW_FEATURES_V1))
        self.assertFalse(set(DIRECTION_FEATURES) & set(RAW_FEATURES_V1))


class DeriveRecordTest(unittest.TestCase):
    def test_one_way_flood(self):
        d = derive_record(FLOOD)
        self.assertEqual(d["dir_fwd_byte_share"], 1.0)
        self.assertEqual(d["dir_byte_pkt_share_gap"], 0.0)
        self.assertEqual(d["dir_bwd_silent"], 1.0)
        self.assertAlmostEqual(d["dir_mean_len_log_ratio"], math.log1p(60))

    def test_large_sender_packets_give_positive_gap(self):
        d = derive_record(BIG_UPLOAD)
        self.assertAlmostEqual(d["dir_fwd_byte_share"], 0.9)
        self.assertAlmostEqual(d["dir_byte_pkt_share_gap"], 0.4)  # 0.9 - 0.5
        self.assertEqual(d["dir_bwd_silent"], 0.0)
        self.assertAlmostEqual(d["dir_mean_len_log_ratio"], math.log1p(900) - math.log1p(100))
        self.assertAlmostEqual(d["dir_iat_mean_log_ratio"], 0.0)

    def test_undefined_values_stay_missing(self):
        empty = {c: 0 for c in DIRECTION_INPUTS}
        d = derive_record(empty)
        self.assertIsNone(d["dir_fwd_byte_share"])
        self.assertIsNone(d["dir_byte_pkt_share_gap"])
        self.assertIsNone(d["dir_bwd_silent"])
        bad = dict(BIG_UPLOAD, total_fwd_packets="abc", total_length_bwd_packets=float("inf"),
                   fwd_iat_mean=-1)
        d = derive_record(bad)
        self.assertIsNone(d["dir_fwd_byte_share"])
        self.assertIsNone(d["dir_byte_pkt_share_gap"])
        self.assertIsNone(d["dir_iat_mean_log_ratio"])
        self.assertEqual(set(derive_record({})), set(DIRECTION_FEATURES))
        self.assertTrue(all(v is None for v in derive_record({}).values()))

    def test_meta_columns_do_not_change_result(self):
        with_meta = dict(BIG_UPLOAD, label="DDoS", source_file="DDoS_x.csv", replay_order=3)
        self.assertEqual(derive_record(with_meta), derive_record(BIG_UPLOAD))

    def test_string_numbers_from_csv(self):
        as_text = {k: str(v) for k, v in BIG_UPLOAD.items()}
        self.assertEqual(derive_record(as_text), derive_record(BIG_UPLOAD))


@unittest.skipUnless(HAS_SK, "pandas·scikit-learn 없음 (Colab에서 실행)")
class PreprocessorTest(unittest.TestCase):
    def setUp(self):
        import pandas as pd
        sys.path.insert(0, str(ROOT / "tests"))
        from synthetic import make_rows

        self.pd = pd
        self.df = pd.DataFrame(make_rows(10))

    def test_pandas_matches_pure_python(self):
        import numpy as np

        from nefty_prep.direction import add_direction_features

        rows = self.df.to_dict("records") + [dict(FLOOD), {c: 0 for c in DIRECTION_INPUTS}]
        frame = add_direction_features(self.pd.DataFrame(rows))
        for i, rec in enumerate(rows):
            expect = derive_record(rec)
            for col in DIRECTION_FEATURES:
                got = frame.iloc[i][col]
                if expect[col] is None:
                    self.assertTrue(np.isnan(got), (i, col))
                else:
                    self.assertAlmostEqual(got, expect[col], places=9, msg=(i, col))

    def test_direction_preprocessor_columns_and_meta(self):
        from nefty_prep.preprocessors import DirectionPreprocessor, RawPreprocessor

        raw = RawPreprocessor().fit(self.df)
        cand = DirectionPreprocessor().fit(self.df)
        self.assertEqual(raw.feature_names_, list(RAW_FEATURES_V1))
        self.assertEqual(cand.feature_names_, list(RAW_FEATURES_V1) + list(DIRECTION_FEATURES))
        out = cand.transform(self.df)
        self.assertEqual(list(out.columns), cand.feature_names_)
        self.assertFalse(META_COLUMNS & set(out.columns))
        self.assertTrue(set(cand.manifest()["dropped_columns"]) >= {"label_v1", "source_file", "replay_order"})
        # 서비스: 원본 레코드(dict 목록, record_id 포함)만 넣어도 같은 결과
        records = [dict(r, record_id=f"r-{i}") for i, r in enumerate(self.df.to_dict("records"))]
        again = cand.transform(self.pd.DataFrame(records))
        self.pd.testing.assert_frame_equal(out.reset_index(drop=True), again.reset_index(drop=True))

    def test_leak_and_missing_column_rejected(self):
        from nefty_prep.preprocessors import DirectionPreprocessor

        with self.assertRaises(ValueError):
            DirectionPreprocessor(input_columns=list(RAW_FEATURES_V1) + ["replay_order"]).fit(self.df)
        fitted = DirectionPreprocessor().fit(self.df)
        with self.assertRaises(KeyError):
            fitted.transform(self.df.drop(columns=["total_bwd_packets"]))

    def test_pipeline_roundtrip_for_service(self):
        import joblib
        from sklearn.pipeline import Pipeline
        from sklearn.tree import DecisionTreeClassifier

        from nefty_prep.preprocessors import DirectionPreprocessor

        y = self.df["label_v1"]
        pipe = Pipeline([("prep", DirectionPreprocessor()), ("model", DecisionTreeClassifier(random_state=42))])
        pipe.fit(self.df, y)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "model.joblib"
            joblib.dump(pipe, path)
            loaded = joblib.load(path)
        one = self.pd.DataFrame([self.df.iloc[0].to_dict()])
        self.assertEqual(list(loaded.predict(one)), list(pipe.predict(one)))


@unittest.skipUnless(HAS_SK, "pandas·scikit-learn 없음 (Colab에서 실행)")
class CompareScriptTest(unittest.TestCase):
    def test_end_to_end_on_synthetic_files(self):
        sys.path.insert(0, str(ROOT / "tests"))
        sys.path.insert(0, str(ROOT / "experiments"))
        import compare_direction as cd
        from synthetic import write_files

        with tempfile.TemporaryDirectory() as d:
            merged, split = write_files(Path(d), n_per_class=40)
            data = cd.load_train_valid(merged, split)
            self.assertGreater(data["info"]["test_rows_excluded"], 0)
            self.assertEqual(set(data), {"train", "valid", "info"})
            models = ["dt", "lgbm"] if HAS_LGBM else ["dt"]
            code = cd.main(["--merged", str(merged), "--split", str(split), "--out", d,
                            "--models", ",".join(models), "--latency-n", "20"])
            self.assertEqual(code, 0)
            out = next(Path(d).glob("*_명현_compare_direction"))
            res = json.loads((out / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(len(res["results"]), 2 * len(models))
            for r in res["results"]:
                self.assertEqual(set(r["valid"]["attacks"]), {"DDoS", "DoS", "Reconnaissance", "Mirai"})
            manifest = json.loads((out / "manifest_myeonghyun_direction.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["features"][-5:], list(DIRECTION_FEATURES))
            self.assertIn("놓친 건수 변화", (out / "report.md").read_text(encoding="utf-8"))


class VerifyStatsTest(unittest.TestCase):
    """표준 라이브러리만 쓰는 재검증 통계 (로컬에서도 실행)."""

    def setUp(self):
        sys.path.insert(0, str(ROOT / "experiments"))
        import verify_stats

        self.vs = verify_stats

    def test_mcnemar_exact_known_values(self):
        p = self.vs.mcnemar_exact_p
        self.assertEqual(p(0, 0), 1.0)
        self.assertEqual(p(5, 5), 1.0)
        self.assertAlmostEqual(p(10, 0), 2 * 0.5 ** 10)         # 0.001953125
        self.assertAlmostEqual(p(0, 10), p(10, 0))
        self.assertAlmostEqual(p(8, 2), 2 * (1 + 10 + 45) / 1024)  # 0.109375
        self.assertLess(p(491, 0), 1e-100)                        # 큰 n에서도 넘치지 않음
        self.assertGreater(p(1000, 950), 0.05)
        with self.assertRaises(ValueError):
            p(-1, 2)

    def test_summarize_deltas(self):
        s = self.vs.summarize_deltas([-10, -20, 5])
        self.assertEqual((s["improved"], s["worse"], s["min"], s["max"]), (2, 1, -20, 5))
        self.assertAlmostEqual(s["mean"], -25 / 3)
        self.assertIsNone(self.vs.summarize_deltas([3])["sd"])
        self.assertEqual(self.vs.summarize_deltas([]), {"n": 0})


@unittest.skipUnless(HAS_SK, "pandas·scikit-learn 없음 (Colab에서 실행)")
class VerifyScriptTest(unittest.TestCase):
    def test_end_to_end_on_synthetic_files(self):
        sys.path.insert(0, str(ROOT / "tests"))
        sys.path.insert(0, str(ROOT / "experiments"))
        import verify_direction as vd
        from synthetic import write_files

        with tempfile.TemporaryDirectory() as d:
            merged, split = write_files(Path(d), n_per_class=60)
            models = ["dt", "lgbm"] if HAS_LGBM else ["dt"]
            code = vd.main(["--merged", str(merged), "--split", str(split), "--out", d,
                            "--models", ",".join(models), "--repeats", "2", "--frac", "0.5", "--latency-n", "10"])
            self.assertEqual(code, 0)
            out = next(Path(d).glob("*_명현_verify_direction"))
            res = json.loads((out / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(set(res["full_train"]), set(models))
            for m in models:
                f = res["full_train"][m]
                self.assertEqual(set(f["mcnemar"]), {"all", "attacks", "normal"})
                self.assertEqual(set(f["derived_importance"]["features"]), set(DIRECTION_FEATURES))
                self.assertEqual(len(res["resample"][m]["rows"]), 2)
                self.assertIn("derive_record_pure_python", f["latency"])
            # 재표본은 train에서만 뽑는다
            self.assertLessEqual(res["resample"][models[0]]["rows"][0]["n_train"], res["info"]["n_train"])
            report = (out / "report.md").read_text(encoding="utf-8")
            for title in ("재실행 일치", "McNemar", "정상 오탐 분해", "파생 특성 중요도", "재표본 반복", "Flow 1건 시간"):
                self.assertIn(title, report)


if __name__ == "__main__":
    unittest.main()
