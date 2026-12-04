import unittest

import pandas as pd

from monitoring import recent_alerts, window_status


def history(marks, predictions=None, timestamps=None):
    observations = pd.DataFrame({
        "현재 판정": ["공격 의심" if mark else "정상 후보" for mark in marks],
        "예측 유형": predictions or ["DDoS" if mark else "정상" for mark in marks],
        "공격 점수": [0.9 if mark else 0.1 for mark in marks],
        "replay_order": range(1, len(marks) + 1),
    })
    if timestamps is not None:
        observations["timestamp"] = timestamps
    return observations


class WindowStatusTest(unittest.TestCase):
    def test_partial_window_has_no_qualifying_streak(self):
        status = window_status(history([1] * 9))
        self.assertEqual(status.state, "정상")
        self.assertEqual(status.count, 9)
        self.assertEqual(status.suspect_ratio, 1.0)
        self.assertEqual(status.streak_count, 0)
        self.assertEqual(status.duration_seconds, 0.0)
        self.assertIsNone(status.streak_start_replay_order)

    def test_exact_threshold_qualifies_from_first_full_window(self):
        source = history([1] * 5 + [0] * 5)
        status = window_status(source)
        self.assertEqual(status.state, "공격 진행 중")
        self.assertEqual(status.streak_count, 1)
        self.assertEqual(status.streak_start_replay_order, 10)
        self.assertEqual(status.duration_seconds, 1.0)
        self.assertEqual(status.suspect_count, 5)
        self.assertEqual(status.suspect_ratio, 0.5)
        self.assertAlmostEqual(status.mean_attack_score, 0.5)

    def test_streak_drops_when_latest_window_no_longer_qualifies(self):
        source = history([1] * 5 + [0] * 5 + [1, 0])
        active = window_status(source.iloc[:-1])
        self.assertEqual(active.streak_count, 2)
        self.assertEqual(active.streak_start_replay_order, 10)
        self.assertEqual(active.duration_seconds, 2.0)
        recovered = window_status(source)
        self.assertEqual(recovered.state, "정상")
        self.assertEqual(recovered.streak_count, 0)
        self.assertIsNone(recovered.streak_start_replay_order)
        self.assertEqual(recovered.duration_seconds, 0.0)
        self.assertEqual(recovered.suspect_count, 4)

    def test_most_recent_tied_attack_selected_and_normal_not_a_candidate(self):
        source = history([1, 1, 1, 1, 0, 1], ["DoS", "정상", "Mirai", "정상", "DDoS", "Benign"])
        source["예측 유형"] = pd.Categorical(source["예측 유형"])
        status = window_status(source)
        self.assertEqual(status.representative_type, "Mirai")
        self.assertIsNone(window_status(history([1], ["정상"])).representative_type)

    def test_duration_uses_replayed_flow_count_and_configured_interval(self):
        source = history([1] * 13, timestamps=[None] * 11 + ["2026-12-02", "2026-11-01"])
        source["replay_order"] *= 10
        status = window_status(source, replay_interval_seconds=0.5)
        self.assertEqual(status.duration_seconds, 2.0)
        self.assertEqual(status.streak_count, 4)
        self.assertEqual(status.streak_start_replay_order, 100)

    def test_chart_and_banner_agree_on_each_available_window(self):
        source = history([1] * 5 + [0] * 5 + [1, 0])
        chart = recent_alerts(source)
        for index, row in chart.iterrows():
            with self.subTest(replay_order=index + 1):
                status = window_status(source.iloc[:index + 1])
                self.assertEqual(status.suspect_ratio, row["공격 의심 비율"])
                self.assertEqual(status.suspect_count, row["공격 의심 건수"])
                self.assertEqual(status.count, row["집계 대상"])

    def test_empty_history_is_normal_with_no_score(self):
        status = window_status(pd.DataFrame())
        self.assertEqual(status.state, "정상")
        self.assertEqual(status.count, 0)
        self.assertIsNone(status.mean_attack_score)


if __name__ == "__main__":
    unittest.main()
