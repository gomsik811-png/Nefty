"""재생 테스트. 실행: PYTHONPATH=src python3 -m unittest discover -s tests -v"""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from nefty_service import MISSING_FEATURE, FlowReplayer, RawSchema
from nefty_service.__main__ import main
from nefty_service.replay import ReplayError

MERGED = (
    "row_id,attack_group,attack_type,source_file,label_v1,ts,dur,pkts\n"
    "0,Benign,b,b.csv,Normal,30,1.0,10\n"
    "1,DDoS,x,x.csv,DDoS,10,2.0,20\n"
    "2,Web,w,w.csv,,20,3.0,30\n"
    "3,Mirai,m,m.csv,Mirai,20,,40\n"
    "4,DoS,d,d.csv,DoS,5,5.0,50\n"
)


class FakeClock:
    def __init__(self):
        self.now = 100.0
        self.sleeps = []

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(round(seconds, 6))
        self.now += seconds


class ReplayTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        self.path = self.dir / "merged.csv"
        self.path.write_text(MERGED, encoding="utf-8")
        self.schema = RawSchema.for_merged_csv(feature_columns=("dur", "pkts"))  # 파일 순서 재생

    def tearDown(self):
        self._tmp.cleanup()

    def test_file_order_ids_and_filter(self):
        items = list(FlowReplayer(self.path, self.schema))
        self.assertEqual([i.meta["row_id"] for i in items], ["0", "1", "3", "4"])  # Web 제외
        self.assertEqual([i.seq for i in items], [1, 2, 3, 4])
        self.assertEqual(items[0].record_id, "r-000001")
        self.assertEqual(items[0].model_input["record_id"], "r-000001")
        self.assertEqual(items[0].features["dur"], 1.0)        # 특성은 float
        self.assertEqual(items[0].meta["attack_group"], "Benign")  # 메타는 원문
        self.assertEqual(items[0].label, "Normal")
        self.assertEqual(items[0].source_line, 2)

    def test_invalid_emit_has_io_schema_error(self):
        items = list(FlowReplayer(self.path, self.schema))
        bad = items[2]
        self.assertFalse(bad.ok)
        self.assertEqual(bad.to_dict(), {"record_id": "r-000003", "seq": 3,
                                         "error": MISSING_FEATURE, "fields": ["dur"]})

    def test_invalid_skip_and_stats(self):
        replayer = FlowReplayer(self.path, self.schema, on_invalid="skip")
        items = list(replayer)
        self.assertEqual([i.seq for i in items], [1, 2, 4])  # seq는 소비됨
        s = replayer.stats
        self.assertEqual((s.read, s.filtered_out, s.replayed, s.invalid, s.emitted), (5, 1, 4, 1, 3))
        self.assertAlmostEqual(s.coverage, 0.75)

    def test_invalid_raise(self):
        with self.assertRaises(ReplayError):
            list(FlowReplayer(self.path, self.schema, on_invalid="raise"))

    def test_sort_by_order_column(self):
        schema = RawSchema.for_merged_csv(feature_columns=("dur", "pkts"), order_column="ts")
        items = list(FlowReplayer(self.path, schema))  # order_column이 있으면 자동 정렬
        self.assertEqual([i.meta["ts"] for i in items], ["5", "10", "20", "30"])

    def test_labels_start_limit(self):
        items = list(FlowReplayer(self.path, self.schema, labels=["ddos", "DoS", "benign"]))
        self.assertEqual([i.label for i in items], ["Normal", "DDoS", "DoS"])
        items = list(FlowReplayer(self.path, self.schema, start=1, limit=2))
        self.assertEqual([i.meta["row_id"] for i in items], ["1", "3"])
        self.assertEqual(list(FlowReplayer(self.path, self.schema, limit=0)), [])

    def test_rate_pacing(self):
        fake = FakeClock()
        replayer = FlowReplayer(self.path, self.schema, rate=2, clock=fake.clock, sleep=fake.sleep)
        self.assertEqual(len(list(replayer)), 4)
        self.assertEqual(fake.sleeps, [0.5, 0.5, 0.5])  # 첫 건은 즉시, 이후 0.5초 간격
        self.assertEqual(replayer.stats.elapsed_s, 1.5)

    def test_rerun_restarts(self):
        replayer = FlowReplayer(self.path, self.schema)
        self.assertEqual(len(list(replayer)), len(list(replayer)))

    def test_records_and_batches(self):
        replayer = FlowReplayer(self.path, self.schema)
        self.assertEqual(len(list(replayer.records())), 3)
        self.assertEqual([len(b) for b in replayer.batches(3)], [3, 1])

    def test_no_group_column_keeps_all_rows(self):
        path = self.dir / "plain.csv"
        path.write_text("dur\n1\n2\n", encoding="utf-8")
        items = list(FlowReplayer(path, RawSchema(feature_columns=("dur",))))
        self.assertEqual(len(items), 2)
        self.assertIsNone(items[0].label)

    def test_bad_arguments(self):
        with self.assertRaises(ValueError):
            FlowReplayer(self.path, self.schema, labels=["Web"])
        with self.assertRaises(ValueError):
            FlowReplayer(self.path, RawSchema(feature_columns=("dur",)), sort=True)
        with self.assertRaises(ValueError):
            FlowReplayer(self.path, self.schema, on_invalid="ignore")
        with self.assertRaises(ReplayError):
            list(FlowReplayer(self.dir / "nope.csv", self.schema))
        with self.assertRaises(ReplayError):
            list(FlowReplayer(self.path, RawSchema(feature_columns=("missing_col",))))


class CliTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.path = Path(self._tmp.name) / "merged.csv"
        self.path.write_text(MERGED, encoding="utf-8")

    def tearDown(self):
        self._tmp.cleanup()

    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def test_validate_cli(self):
        code, out, _ = self.run_cli("validate", str(self.path), "--merged")
        self.assertEqual(code, 1)
        self.assertIn("MISSING_FEATURE", out)
        code, out, _ = self.run_cli("validate", str(self.path), "--merged", "--allow-missing", "--json")
        self.assertEqual(code, 0)
        self.assertTrue(json.loads(out)["ok"])

    def test_replay_cli(self):
        code, out, err = self.run_cli("replay", str(self.path), "--merged", "--features", "dur,pkts", "--skip-invalid",
                                      "--order-col", "ts", "--with-label")
        lines = [json.loads(line) for line in out.splitlines()]
        self.assertEqual(code, 1)  # 오류 레코드 1건 있음
        self.assertEqual([r["true_label"] for r in lines], ["DoS", "DDoS", "Normal"])
        self.assertEqual(json.loads(err)["replay_stats"]["invalid"], 1)

    def test_cli_missing_file(self):
        code, _, err = self.run_cli("replay", "nope.csv", "--features", "dur")
        self.assertEqual(code, 2)
        self.assertIn("파일이 없습니다", err)


if __name__ == "__main__":
    unittest.main()
