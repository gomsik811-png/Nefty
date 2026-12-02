"""모델 입력 구성 테스트: 전처리 명세의 특성만 명세 순서대로, 메타는 레코드에 유지.

실행: PYTHONPATH=src python3 -m unittest discover -s tests -v
"""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from nefty_service import (
    FEATURE_SPEC_GUIDE,
    FeatureSpecError,
    FlowReplayer,
    RawSchema,
    load_manifest,
    validate_flow_csv,
)
from nefty_service.__main__ import main
from nefty_service.replay import ReplayError

# 예시 서비스 샘플 CSV
# - 팀 분류 범위(Benign·DDoS·DoS·Mirai·Recon) + 범위 밖 Spoofing 1건
# - replay_order는 파일 순서와 다름, 수집 시각(collected_at) 빈 행 2건(f3, f5)
# - proto_flag: CSV에는 있지만 전처리 명세 features에는 없는 원본 컬럼
SAMPLE = (
    "flow_id,src_ip,label,replay_order,collected_at,duration,pkt_count,proto_flag,byte_mean\n"
    "f1,10.0.0.1,DDoS,3,2026-11-30T10:00:03,0.10,100,1,60.5\n"
    "f2,10.0.0.2,Benign,1,2026-11-30T10:00:01,1.50,12,0,300.0\n"
    "f3,10.0.0.3,Recon,2,,0.02,2,1,40.0\n"
    "f4,10.0.0.4,Spoofing,4,2026-11-30T10:00:04,0.30,5,1,70.0\n"
    "f5,10.0.0.5,Mirai,5,,0.05,30,1,64.0\n"
    "f6,10.0.0.6,DoS,6,2026-11-30T10:00:06,2.00,500,0,1500.0\n"
)
# 팀 전처리 명세 형식 (수성 src/nefty/preprocess.py manifest()와 같은 키). 순서가 CSV 헤더와 다르다.
MANIFEST = {
    "preprocess_id": "pre01-예시",
    "raw_schema": "raw-v1",
    "label_map": "label-v1",
    "dropped_columns": ["flow_id", "src_ip", "label", "replay_order", "collected_at"],
    "features": ["byte_mean", "duration", "pkt_count"],
}
SPEC = MANIFEST["features"]
ROLES = {"group_column": "label", "order_column": "replay_order", "time_column": "collected_at"}


class ModelInputTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        self.path = self.dir / "service_sample.csv"
        self.path.write_text(SAMPLE, encoding="utf-8")
        self.manifest_path = self.dir / "manifest.json"
        self.manifest_path.write_text(json.dumps(MANIFEST, ensure_ascii=False), encoding="utf-8")
        self.schema = RawSchema.from_manifest(load_manifest(self.manifest_path), **ROLES)

    def tearDown(self):
        self._tmp.cleanup()

    # ---- 명세 특성만, 명세 순서대로 ----
    def test_model_input_is_spec_features_in_spec_order(self):
        items = list(FlowReplayer(self.path, self.schema))
        self.assertEqual(len(items), 5)  # Spoofing 제외
        for item in items:
            self.assertEqual(list(item.features), SPEC)
            self.assertEqual(list(item.model_input), ["record_id", *SPEC])
        first = items[0]  # replay_order 1 = f2
        self.assertEqual(first.model_input,
                         {"record_id": "r-000001", "byte_mean": 300.0, "duration": 1.5, "pkt_count": 12.0})
        self.assertEqual(first.feature_values, [300.0, 1.5, 12.0])

    def test_columns_outside_spec_never_reach_model(self):
        for item in FlowReplayer(self.path, self.schema):
            for col in ("label", "replay_order", "collected_at", "flow_id", "src_ip", "proto_flag"):
                self.assertNotIn(col, item.model_input)

    def test_records_helper_yields_model_input(self):
        records = list(FlowReplayer(self.path, self.schema).records())
        self.assertEqual([list(r) for r in records], [["record_id", *SPEC]] * 5)

    # ---- 메타는 레코드에 남김 ----
    def test_meta_kept_for_replay_display_eval(self):
        items = list(FlowReplayer(self.path, self.schema))
        for item in items:
            self.assertTrue({"label", "replay_order", "collected_at", "proto_flag"} <= set(item.meta))
        self.assertEqual([i.meta["label"] for i in items], ["Benign", "Recon", "DDoS", "Mirai", "DoS"])
        self.assertEqual([i.label for i in items], ["Normal", "Reconnaissance", "DDoS", "Mirai", "DoS"])
        out = items[0].to_dict()
        self.assertEqual(list(out["input"]), SPEC)
        self.assertEqual(out["meta"]["replay_order"], "1")

    # ---- 수집 시각이 비어도 replay_order로 재생 ----
    def test_replay_order_with_empty_collected_at(self):
        replayer = FlowReplayer(self.path, self.schema)  # order_column이 있으면 자동 정렬
        items = list(replayer)
        self.assertEqual([i.meta["replay_order"] for i in items], ["1", "2", "3", "5", "6"])
        self.assertEqual([i.meta["flow_id"] for i in items], ["f2", "f3", "f1", "f5", "f6"])
        self.assertEqual([i.meta["collected_at"] == "" for i in items], [False, True, False, True, False])
        self.assertTrue(all(i.ok for i in items))
        self.assertEqual((replayer.stats.time_missing, replayer.stats.invalid), (2, 0))

    def test_file_order_option(self):
        items = list(FlowReplayer(self.path, self.schema, sort=False))
        self.assertEqual([i.meta["flow_id"] for i in items], ["f1", "f2", "f3", "f5", "f6"])

    def test_validation_with_manifest(self):
        report = validate_flow_csv(self.path, self.schema)
        self.assertTrue(report.ok, report.summary())
        self.assertTrue(report.feature_spec)
        self.assertEqual(report.feature_columns, SPEC)
        self.assertEqual((report.rows, report.valid_rows, report.time_missing), (6, 6, 2))
        self.assertIn("proto_flag", report.excluded_columns)

    # ---- 명세 없음/잘못된 명세: 모델 입력을 만들기 전에 안내 ----
    def test_no_spec_raises_guide_before_replay(self):
        with self.assertRaises(FeatureSpecError) as ctx:
            FlowReplayer(self.path, RawSchema(**ROLES))
        self.assertIn("--manifest", str(ctx.exception))
        self.assertIn("--features", str(ctx.exception))

    def test_no_spec_validation_shows_candidates_and_guide(self):
        report = validate_flow_csv(self.path, RawSchema(**ROLES))
        self.assertFalse(report.feature_spec)
        self.assertEqual(report.notices, [FEATURE_SPEC_GUIDE])
        self.assertIn("특성 후보", report.summary())

    def test_manifest_without_features(self):
        with self.assertRaises(ValueError) as ctx:
            RawSchema.from_manifest({"preprocess_id": "x", "dropped_columns": ["label"]})
        self.assertIn("--manifest", str(ctx.exception))
        with self.assertRaises(ValueError):
            RawSchema.from_manifest({"features": []})

    def test_bad_specs(self):
        leaky = RawSchema.from_manifest({"features": ["duration", "replay_order"]}, **ROLES)
        with self.assertRaises(FeatureSpecError):
            FlowReplayer(self.path, leaky)
        self.assertIn("누수", validate_flow_csv(self.path, leaky).file_errors[0])
        dup = RawSchema(feature_columns=("duration", "duration"))
        with self.assertRaises(FeatureSpecError):
            FlowReplayer(self.path, dup)
        absent = RawSchema(feature_columns=("duration", "not_in_csv"), **ROLES)
        with self.assertRaises(ReplayError):
            list(FlowReplayer(self.path, absent))

    # ---- CLI ----
    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def test_cli_replay_with_manifest(self):
        code, out, err = self.run_cli("replay", str(self.path), "--manifest", str(self.manifest_path),
                                      "--group-col", "label", "--order-col", "replay_order",
                                      "--time-col", "collected_at", "--limit", "5")
        self.assertEqual(code, 0, err)
        lines = [json.loads(line) for line in out.splitlines()]
        self.assertEqual(len(lines), 5)
        self.assertTrue(all(list(r["input"]) == SPEC for r in lines))
        self.assertEqual([r["meta"]["replay_order"] for r in lines], ["1", "2", "3", "5", "6"])

    def test_cli_replay_without_spec_prints_guide(self):
        code, out, err = self.run_cli("replay", str(self.path), "--group-col", "label")
        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("모델 입력 특성 명세가 없습니다", err)

    def test_cli_manifest_and_features_conflict(self):
        code, _, err = self.run_cli("replay", str(self.path), "--manifest", str(self.manifest_path),
                                    "--features", "duration")
        self.assertEqual(code, 2)
        self.assertIn("함께 쓸 수 없습니다", err)


if __name__ == "__main__":
    unittest.main()
