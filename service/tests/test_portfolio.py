import json
import os
import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from app import TYPE_COLORS
from inference import CLASS_NAMES
from portfolio import architecture, slides
from portfolio.build_demo_summary import summarize_replay
from portfolio.content import (
    ATTACK_STATE, NORMAL_STATE, STYLE_PATH, WARMUP_STATE, load_content, load_demo_summary,
    load_feature_correlation, state_segments, top_features, transition_text,
)
from portfolio.feature_correlation import CLASSES, correlation_table
from portfolio.make_colab_notebook import MODULE_PATH, NOTEBOOK_PATH, build_notebook


def synthetic_correlation():
    """A small labelled frame where one column follows the type and one is constant."""
    labels = np.repeat(np.arange(5), 40)
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({
        "syn_flag_number": labels * 10.0 + rng.normal(0, 0.1, len(labels)),
        "Rate": rng.normal(0, 1, len(labels)),
        "Telnet": np.zeros(len(labels)),
        "total_bwd_packets": np.where(labels == 0, 5.0, 0.0) + rng.normal(0, 0.1, len(labels)),
        "IAT": np.where(labels == 2, np.inf, rng.normal(0, 1, len(labels))),
    })
    return frame, labels


def displayed_stats(node):
    """Yield every content entry that shows a number with a label."""
    if isinstance(node, dict):
        if "value" in node and "label" in node:
            yield node
        for child in node.values():
            yield from displayed_stats(child)
    elif isinstance(node, list):
        for child in node:
            yield from displayed_stats(child)


class PortfolioContentTests(unittest.TestCase):
    def setUp(self):
        self.content = load_content()

    def test_every_displayed_number_names_its_source(self):
        stats = list(displayed_stats(self.content))
        self.assertGreater(len(stats), 20)
        for stat in stats:
            with self.subTest(stat=stat["label"]):
                self.assertTrue(str(stat.get("source", "")).strip())

    def test_type_names_and_colors_match_the_dashboard(self):
        self.assertEqual([item["name"] for item in self.content["types"]], list(CLASS_NAMES))
        self.assertEqual([item["color"] for item in self.content["types"]], TYPE_COLORS)

    def test_every_html_slide_renders_its_title_and_numbers(self):
        slides_ = self.content["slides"]
        self.assertEqual(len({slide["id"] for slide in slides_}), len(slides_))
        for number, slide in enumerate(slides_, start=1):
            if slide["kind"] != "html":
                continue
            with self.subTest(slide=slide["id"]):
                html = slides.slide_html(number, len(slides_), slide, self.content)
                self.assertIn(slides.text(slide["title"]), html)
                self.assertIn(f'id="pf-{slide["id"]}"', html)
                for stat in displayed_stats(slide):
                    self.assertIn(slides.text(stat["value"]), html)

    def test_model_lineup_highlights_the_best_value_of_each_column(self):
        lineup = next(slide for slide in self.content["slides"] if slide["id"] == "lineup")
        higher_is_better = [True, False, False, True, False, False, True, False]
        rows = lineup["rows"]
        self.assertEqual([row["name"] for row in rows if row.get("pick")], ["LightGBM"])
        for column, higher in enumerate(higher_is_better, start=1):
            values = [float(re.sub(r"[^\d.]", "", row["values"][column - 1])) for row in rows]
            best = max(values) if higher else min(values)
            with self.subTest(column=lineup["columns"][column]):
                marked = [row["name"] for row in rows if column in row.get("best", [])]
                self.assertEqual(marked, [row["name"] for row, value in zip(rows, values) if value == best])
        html = slides.slide_html(1, 1, lineup, self.content)
        self.assertEqual(html.count('class="pf-best"'), 1)
        self.assertEqual(html.count('class="pf-out"'), 2)

    def test_stylesheet_survives_the_st_html_sanitizer(self):
        # st.html removes a style block whose text looks like it contains a tag.
        css = STYLE_PATH.read_text(encoding="utf-8")
        self.assertIsNone(re.search(r"<[/\w]", css))

    def test_text_is_escaped_and_only_bold_markup_is_kept(self):
        self.assertEqual(slides.rich("<i>**굵게**</i>"), "&lt;i&gt;<b>굵게</b>&lt;/i&gt;")


class AppendixAndDiagramTests(unittest.TestCase):
    def setUp(self):
        self.content = load_content()

    def test_appendix_lists_every_model_feature_once(self):
        preprocess = json.loads((Path(__file__).resolve().parents[1] / "artifacts/split_v3/preprocess.json").read_text())
        appendix = [slide for slide in self.content["slides"] if slide["layout"] == "glossary"]
        self.assertEqual(len(appendix), 2)
        self.assertEqual([slide["id"] for slide in self.content["slides"][-2:]], ["refs", "wbs"])
        areas = {area["name"]: area["columns"] for area in slides.column_areas(self.content)}
        shown = [column for slide in appendix for names in slide["areas"] for name in names for column in areas[name]]
        self.assertEqual(sorted(shown), sorted(preprocess["features"]))
        self.assertEqual(len(shown), len(set(shown)))
        html = "".join(slides.glossary_body(slide, self.content) for slide in appendix)
        self.assertEqual(html.count("<tr>"), 69)
        self.assertNotIn("[보충]", html)

    def test_team_opens_the_deck_and_wbs_gantt_marks_only_listed_days(self):
        self.assertEqual(self.content["slides"][0]["id"], "team")
        wbs = self.content["slides"][-1]
        areas = {area["name"] for area in wbs["areas"]}
        self.assertEqual(len(wbs["tasks"]), 15)
        for task in wbs["tasks"]:
            self.assertIn(task["area"], areas)
            self.assertTrue(task["days"])
            self.assertTrue(all(0 <= day < len(wbs["days"]) and not wbs["days"][day].get("off") for day in task["days"]))
        html = slides.slide_html(len(self.content["slides"]), len(self.content["slides"]), wbs, self.content)
        self.assertEqual(html.count('class="pf-wbs-task"'), 15)
        self.assertEqual(html.count('<i class="pf-wbs-bar'), sum(len(task["days"]) for task in wbs["tasks"]))

    def test_diagram_edges_connect_known_nodes_and_current_reaches_the_operator(self):
        nodes = set(architecture.N) | {"op"}
        edges = {edge.id: edge for edge in architecture.EDGES}
        for edge in edges.values():
            with self.subTest(edge=edge.id):
                self.assertIn(edge.target, nodes)
        steps = [edge_id for ids, _ in architecture.TIMELINE for edge_id in ids]
        self.assertEqual(architecture.SOURCES[steps[0]], "shop")
        self.assertEqual(edges[steps[0]].target, "pdb")
        self.assertEqual(edges[steps[-1]].target, "op")
        self.assertTrue(all(architecture.SOURCES[edge_id] in nodes for edge_id in steps))
        document = architecture.architecture_html()
        self.assertEqual(document.count("<script>"), 1)
        self.assertIn("prefers-reduced-motion", document)


class KeyColumnsTests(unittest.TestCase):
    def setUp(self):
        self.content = load_content()
        self.slide = next(slide for slide in self.content["slides"] if slide["id"] == "columns")

    def test_areas_cover_the_69_model_features_with_a_note_each(self):
        columns = [column for area in self.slide["areas"] for column in area["columns"]]
        self.assertEqual(len(columns), 69)
        self.assertEqual(len(set(columns)), 69)
        self.assertEqual(set(self.slide["feature_notes"]), set(columns))

    def test_correlation_table_ranks_the_type_column_first_and_skips_constants(self):
        frame, labels = synthetic_correlation()
        rows = correlation_table(frame, labels, CLASSES)
        by_name = {row["feature"]: row for row in rows}
        self.assertEqual(rows[0]["feature"], "syn_flag_number")
        self.assertGreater(rows[0]["eta"], 0.99)
        self.assertIsNone(by_name["Telnet"]["eta"])
        self.assertEqual(rows[-1]["feature"], "Telnet")
        self.assertLess(by_name["total_bwd_packets"]["r_attack"], -0.9)
        self.assertGreater(by_name["total_bwd_packets"]["by_type"]["Normal"], 0.9)
        self.assertEqual(by_name["IAT"]["rows"], 160)

    def test_slide_shows_pending_notice_then_top_five_from_colab_output(self):
        number, total = 4, len(self.content["slides"])
        pending = slides.slide_html(number, total, self.slide, self.content)
        self.assertIn(slides.text(self.slide["pending"]), pending)

        frame, labels = synthetic_correlation()
        result = {"source": "Colab 실행 (테스트)", "rows": len(labels), "classes": CLASSES, "metric": "eta",
                  "features": correlation_table(frame, labels, CLASSES)}
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "feature_correlation.json"
            path.write_text(json.dumps(result), encoding="utf-8")
            loaded = load_feature_correlation(path)
        html = slides.slide_html(number, total, self.slide, self.content, loaded)
        self.assertNotIn(slides.text(self.slide["pending"]), html)
        self.assertIn("<code>syn_flag_number</code>", html)
        self.assertIn(slides.text(self.slide["feature_notes"]["syn_flag_number"]), html)
        self.assertIn("Colab 실행 (테스트)", html)
        self.assertEqual([row["feature"] for row in top_features(loaded, 5)][0], "syn_flag_number")
        self.assertNotIn("Telnet", [row["feature"] for row in top_features(loaded, 5)])

    def test_committed_colab_output_backs_the_result_title_and_notes(self):
        result = load_feature_correlation()
        self.assertIsNotNone(result)
        self.assertEqual((result["split_version"], result["rows"], len(result["features"])), ("split_v3", 1747183, 69))
        top = [row["feature"] for row in top_features(result, self.slide["top_count"])]
        self.assertEqual(top, self.slide["result_features"])
        html = slides.slide_html(4, len(self.content["slides"]), self.slide, self.content, result)
        self.assertIn(slides.text(self.slide["result_title"]), html)

    def test_missing_or_broken_correlation_output_is_ignored(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / "bad.json").write_text(json.dumps({"source": "x", "rows": 1, "classes": CLASSES,
                                                             "features": []}), encoding="utf-8")
            self.assertIsNone(load_feature_correlation(directory / "missing.json"))
            self.assertIsNone(load_feature_correlation(directory / "bad.json"))

    def test_colab_notebook_runs_the_tested_module(self):
        notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
        self.assertEqual(notebook, json.loads(json.dumps(build_notebook())))
        code_cells = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
        self.assertIn(MODULE_PATH.read_text(encoding="utf-8"), code_cells)


class DemoSummaryTests(unittest.TestCase):
    def test_recorded_summary_matches_the_service_record(self):
        summary = load_demo_summary()
        self.assertEqual((summary["total"], summary["suspect_count"], summary["type_match"]), (60, 40, 58))
        self.assertEqual(transition_text(summary), "#1 정상 → #12 공격 진행 중 → #56 정상")
        self.assertEqual(
            state_segments(summary),
            [(1, 9, WARMUP_STATE), (10, 11, NORMAL_STATE), (12, 55, ATTACK_STATE), (56, 60, NORMAL_STATE)],
        )

    def test_demo_title_follows_the_summary(self):
        slide = next(slide for slide in load_content()["slides"] if slide["id"] == "demo")
        self.assertIn("#12–#55", slides.demo_title(slide, load_demo_summary()))
        self.assertEqual(slides.demo_title(slide, None), slide["fallback_title"])

    def test_missing_or_inconsistent_summary_is_ignored(self):
        recorded = json.loads(Path(slides.__file__).with_name("demo_summary.json").read_text(encoding="utf-8"))
        broken = dict(recorded, transitions=[{"position": 1, "replay_order": 1, "state": "정상"},
                                             {"position": 61, "replay_order": 61, "state": "공격 진행 중"}])
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / "bad.json").write_text("{", encoding="utf-8")
            (directory / "broken.json").write_text(json.dumps(broken), encoding="utf-8")
            self.assertIsNone(load_demo_summary(directory / "missing.json"))
            self.assertIsNone(load_demo_summary(directory / "bad.json"))
            self.assertIsNone(load_demo_summary(directory / "broken.json"))

    def test_player_payload_cannot_close_its_script_early(self):
        summary = load_demo_summary()
        summary["transitions"][1] = dict(summary["transitions"][1], state="</script><b>x</b>")
        document = slides.demo_player_html(summary)
        self.assertEqual(document.count("</script>"), 1)


class ReplaySummaryTests(unittest.TestCase):
    def test_window_changes_follow_the_dashboard_rules(self):
        scores = [0.0] * 11 + [0.99] * 14 + [0.0] * 10
        predicted = ["정상"] * 11 + ["DDoS"] * 14 + ["정상"] * 10
        actual = list(predicted)
        actual[12] = "DoS"
        actual[30] = pd.NA
        history = pd.DataFrame({
            "replay_order": range(1, 36),
            "공격 점수": scores,
            "예측 유형": predicted,
            "실제 유형": actual,
        })

        summary = summarize_replay(history)

        self.assertEqual(
            [(change["position"], change["state"]) for change in summary["transitions"]],
            [(1, NORMAL_STATE), (16, ATTACK_STATE), (31, NORMAL_STATE)],
        )
        self.assertEqual((summary["total"], summary["suspect_count"]), (35, 14))
        self.assertEqual((summary["labelled"], summary["type_match"]), (34, 33))


class PortfolioPageTests(unittest.TestCase):
    def run_home(self):
        app = AppTest.from_file("../home.py", default_timeout=30)
        app.run()
        self.assertFalse(app.exception, app.exception)
        return app

    def test_home_opens_the_introduction_page_first(self):
        app = self.run_home()
        keys = {button.key for button in app.button}
        self.assertTrue({"pf_play_cover", "pf_play_demo"} <= keys)

    def test_page_opens_without_summary_or_architecture_image(self):
        with TemporaryDirectory() as temporary:
            missing = Path(temporary)
            with patch("portfolio.content.DEMO_SUMMARY_PATH", missing / "demo_summary.json"), \
                    patch("portfolio.content.ARCHITECTURE_PATH", missing / "architecture.png"):
                app = self.run_home()
        self.assertIn("pf_play_demo", {button.key for button in app.button})

    def test_page_opens_with_a_colab_correlation_output(self):
        frame, labels = synthetic_correlation()
        result = {"source": "Colab 실행 (테스트)", "rows": len(labels), "classes": CLASSES, "metric": "eta",
                  "features": correlation_table(frame, labels, CLASSES)}
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "feature_correlation.json"
            path.write_text(json.dumps(result), encoding="utf-8")
            with patch("portfolio.content.FEATURE_CORRELATION_PATH", path):
                app = self.run_home()
        self.assertIn("pf_play_demo", {button.key for button in app.button})

    def open_dashboard(self, run_id):
        app = self.run_home()
        app.button(key="pf_play_cover").click().run()
        self.assertFalse(app.exception, app.exception)
        self.assertFalse(app.error, app.error)
        self.assertTrue(any(run_id in caption.value for caption in app.caption))
        return app

    def assert_live_detection(self, run_id):
        app = self.open_dashboard(run_id)
        self.assertEqual([button.label for button in app.button], ["탐지 시작", "초기화"])
        self.assertEqual(len(app.get("file_uploader")), 0)

        next(button for button in app.button if button.label == "탐지 시작").click().run()
        self.assertFalse(app.exception, app.exception)
        self.assertFalse(app.error, app.error)
        self.assertTrue(app.session_state["running"])
        self.assertEqual(app.session_state["cursor"], 1)
        metrics = {metric.label: metric.value for metric in app.metric}
        self.assertEqual(metrics["수신 Flow"], "1건")
        self.assertIn("정상", metrics)
        self.assertTrue(any("구간 집계 1/10건" in item.value for item in app.markdown))
        self.assertIsNone(app.selectbox(key="detail_flow").value)
        self.assertEqual([expander.label for expander in app.expander if "정답" in expander.label],
                         ["검증 · 정답 라벨과 비교"])

        next(button for button in app.button if button.label == "일시 중지").click().run()
        self.assertFalse(app.session_state["running"])
        paused_cursor = app.session_state["cursor"]
        next(button for button in app.button if button.label == "탐지 재개").click().run()
        self.assertFalse(app.exception, app.exception)
        self.assertTrue(app.session_state["running"])
        self.assertEqual(app.session_state["cursor"], paused_cursor + 1)

    def test_dashboard_starts_live_detection_with_the_introduction_model(self):
        with patch.dict(os.environ):
            os.environ.pop("NEFTY_MODEL_PROFILE", None)
            os.environ.pop("NEFTY_ALLOW_UPLOAD", None)
            self.assert_live_detection("20261204-0753_현우_lgbm_raw")

    def test_dashboard_starts_live_detection_with_the_official_model_when_selected(self):
        with patch.dict(os.environ, {"NEFTY_MODEL_PROFILE": "split_v2"}):
            os.environ.pop("NEFTY_ALLOW_UPLOAD", None)
            self.assert_live_detection("20261202-0746_승민_lgbm_raw")

    def test_csv_upload_returns_only_when_enabled(self):
        with patch.dict(os.environ, {"NEFTY_ALLOW_UPLOAD": "1"}):
            os.environ.pop("NEFTY_MODEL_PROFILE", None)
            app = self.open_dashboard("20261204-0753_현우_lgbm_raw")
        self.assertEqual(len(app.get("file_uploader")), 1)


if __name__ == "__main__":
    unittest.main()
