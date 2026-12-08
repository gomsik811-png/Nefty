import json
import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from app import TYPE_COLORS
from inference import CLASS_NAMES
from portfolio import slides
from portfolio.build_demo_summary import summarize_replay
from portfolio.content import (
    ATTACK_STATE, NORMAL_STATE, STYLE_PATH, WARMUP_STATE, load_content, load_demo_summary, state_segments,
    transition_text,
)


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

    def test_stylesheet_survives_the_st_html_sanitizer(self):
        # st.html removes a style block whose text looks like it contains a tag.
        css = STYLE_PATH.read_text(encoding="utf-8")
        self.assertIsNone(re.search(r"<[/\w]", css))

    def test_text_is_escaped_and_only_bold_markup_is_kept(self):
        self.assertEqual(slides.rich("<i>**굵게**</i>"), "&lt;i&gt;<b>굵게</b>&lt;/i&gt;")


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

    def test_play_button_switches_to_the_dashboard(self):
        app = self.run_home()
        app.button(key="pf_play_cover").click().run()
        self.assertFalse(app.exception, app.exception)
        self.assertNotIn("pf_play_cover", {button.key for button in app.button})


if __name__ == "__main__":
    unittest.main()
