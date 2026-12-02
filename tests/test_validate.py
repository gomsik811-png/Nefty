"""입력 검증 테스트. 실행: PYTHONPATH=src python3 -m unittest discover -s tests -v"""

import tempfile
import unittest
from pathlib import Path

from nefty_service import (
    INVALID_VALUE,
    MISSING_FEATURE,
    RawSchema,
    to_label,
    validate_flow_csv,
    validate_record,
)


def write_csv(dir_: Path, text: str, name: str = "flows.csv", encoding: str = "utf-8") -> Path:
    path = dir_ / name
    path.write_text(text, encoding=encoding)
    return path


class ValidateRecordTest(unittest.TestCase):
    def test_valid_record(self):
        self.assertEqual(validate_record({"a": "1", "b": "2.5e3"}, ["a", "b"]), [])

    def test_missing_and_invalid_codes(self):
        errors = validate_record({"a": "", "b": "abc", "c": "inf"}, ["a", "b", "c", "d"])
        self.assertEqual([e.code for e in errors], [MISSING_FEATURE, INVALID_VALUE])
        self.assertEqual(errors[0].fields, ("a", "d"))
        self.assertEqual(errors[1].fields, ("b", "c"))
        self.assertEqual(errors[0].to_dict(), {"error": MISSING_FEATURE, "fields": ["a", "d"]})

    def test_nan_tokens_are_missing(self):
        for token in ("NaN", "nan", "null", " ", "NA"):
            errors = validate_record({"a": token}, ["a"])
            self.assertEqual(errors[0].code, MISSING_FEATURE, token)

    def test_allow_missing_and_inf(self):
        schema = RawSchema(allow_missing=True, allow_inf=True)
        self.assertEqual(validate_record({"a": "", "b": "-inf"}, ["a", "b"], schema), [])

    def test_native_numbers_and_bool(self):
        self.assertEqual(validate_record({"a": 3, "b": 1.5}, ["a", "b"]), [])
        self.assertEqual(validate_record({"a": True}, ["a"])[0].code, INVALID_VALUE)


class ToLabelTest(unittest.TestCase):
    def test_mapping(self):
        self.assertEqual(to_label("Benign"), "Normal")
        self.assertEqual(to_label("recon"), "Reconnaissance")
        self.assertEqual(to_label("DDoS"), "DDoS")
        self.assertIsNone(to_label("Web-based"))
        self.assertIsNone(to_label(""))
        self.assertIsNone(to_label(None))


class ValidateFileTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_clean_file_passes(self):
        path = write_csv(self.dir, "flow_id,dur,pkts\nf1,0.5,10\nf2,1.0,20\n")
        report = validate_flow_csv(path, RawSchema(meta_columns=("flow_id",)))
        self.assertTrue(report.ok, report.summary())
        self.assertEqual(report.feature_columns, ["dur", "pkts"])
        self.assertEqual((report.rows, report.valid_rows), (2, 2))

    def test_row_errors_are_counted(self):
        path = write_csv(self.dir, "dur,pkts\n0.5,10\n,20\nabc,inf\n1,2,3\n")
        report = validate_flow_csv(path)
        self.assertFalse(report.ok)
        self.assertEqual(report.rows, 4)
        self.assertEqual(report.valid_rows, 1)
        self.assertEqual(report.error_counts, {MISSING_FEATURE: 1, INVALID_VALUE: 2})
        self.assertEqual(report.column_errors["dur"], {MISSING_FEATURE: 1, INVALID_VALUE: 1})
        self.assertEqual(report.column_errors["<extra_fields>"], {INVALID_VALUE: 1})
        self.assertEqual(report.samples[0], {"line": 3, "error": MISSING_FEATURE, "fields": ["dur"]})

    def test_short_row_is_missing_feature(self):
        path = write_csv(self.dir, "dur,pkts\n0.5\n")
        report = validate_flow_csv(path)
        self.assertEqual(report.error_counts, {MISSING_FEATURE: 1})

    def test_missing_required_column_is_file_error(self):
        path = write_csv(self.dir, "dur\n1\n")
        report = validate_flow_csv(path, RawSchema(feature_columns=("dur", "pkts")))
        self.assertFalse(report.ok)
        self.assertIn("pkts", report.file_errors[0])
        self.assertEqual(report.rows, 0)

    def test_duplicate_header(self):
        path = write_csv(self.dir, "dur,dur\n1,2\n")
        self.assertIn("중복 컬럼", validate_flow_csv(path).file_errors[0])

    def test_empty_and_absent_file(self):
        self.assertIn("빈 파일", validate_flow_csv(write_csv(self.dir, "")).file_errors[0])
        self.assertIn("파일이 없습니다", validate_flow_csv(self.dir / "nope.csv").file_errors[0])

    def test_bom_header(self):
        path = write_csv(self.dir, "dur,pkts\n1,2\n", encoding="utf-8-sig")
        self.assertEqual(validate_flow_csv(path).header, ["dur", "pkts"])

    def test_all_meta_means_no_features(self):
        path = write_csv(self.dir, "a\n1\n")
        report = validate_flow_csv(path, RawSchema(meta_columns=("a",)))
        self.assertIn("특성 컬럼이 없습니다", report.file_errors[0])

    def test_merged_schema_labels_and_order(self):
        path = write_csv(self.dir,
                         "row_id,attack_group,attack_type,source_file,label_v1,ts,dur\n"
                         "0,Benign,b,b.csv,Normal,3,1\n"
                         "1,DDoS,x,x.csv,DDoS,1,2\n"
                         "2,Web,w,w.csv,,2,3\n"
                         "3,DDoS,x,x.csv,DDoS,?,4\n")
        schema = RawSchema.for_merged_csv(order_column="ts")
        report = validate_flow_csv(path, schema)
        self.assertTrue(report.ok, report.summary())
        self.assertEqual(report.feature_columns, ["dur"])
        self.assertEqual(report.label_counts, {"Normal": 1, "DDoS": 2, "(제외)": 1})
        self.assertEqual(report.order_descending, 1)
        self.assertEqual(report.order_unparsed, 1)

    def test_max_rows(self):
        path = write_csv(self.dir, "a\n" + "1\n" * 10)
        report = validate_flow_csv(path, max_rows=3)
        self.assertEqual(report.rows, 3)
        self.assertTrue(report.truncated)

    def test_from_manifest(self):
        schema = RawSchema.from_manifest({"features": ["dur", "pkts"], "dropped_columns": ["src_ip", "dur"]})
        self.assertEqual(schema.feature_columns, ("dur", "pkts"))
        self.assertEqual(schema.meta_columns, ("src_ip",))


if __name__ == "__main__":
    unittest.main()
