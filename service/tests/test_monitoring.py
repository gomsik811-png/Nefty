import unittest

import pandas as pd

from monitoring import window_status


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
        status = window_status(history([1, 1]), window=3, min_windows=1)
        self.assertEqual(status.status, "의심 관찰")
        self.assertEqual(status.consecutive_windows, 0)
        self.assertEqual(status.window_count, 2)
        self.assertIsNone(status.start_replay_order)

    def test_exact_threshold_and_three_qualifying_windows(self):
        source = history([1, 1, 0, 1, 0, 1, 1])
        status = window_status(source, window=5, focus_percent=60, min_windows=3)
        self.assertEqual(status.status, "의심 집중")
        self.assertEqual(status.consecutive_windows, 3)
        self.assertEqual(status.start_replay_order, 5)
        self.assertEqual(status.suspect_count, 3)
        self.assertAlmostEqual(status.suspect_ratio, 0.6)
        self.assertAlmostEqual(status.mean_attack_score, 0.58)

    def test_streak_drops_when_latest_window_no_longer_qualifies(self):
        source = history([1, 1, 1, 0, 0])
        status = window_status(source, window=3, focus_percent=60, min_windows=2)
        self.assertEqual(status.status, "의심 관찰")
        self.assertEqual(status.consecutive_windows, 0)
        self.assertEqual(status.suspect_count, 1)

    def test_most_recent_tied_attack_selected_and_normal_not_a_candidate(self):
        source = history([1, 1, 1, 1, 0], ["DoS", "정상", "Mirai", "정상", "DDoS"])
        status = window_status(source)
        self.assertEqual(status.representative_type, "Mirai")
        self.assertIsNone(window_status(history([1], ["정상"])).representative_type)

    def test_timestamp_span_requires_complete_monotonic_capture_times(self):
        timestamps = [f"2026-12-01T10:00:0{i}" for i in range(4)]
        status = window_status(history([1] * 4, timestamps=timestamps), window=2)
        self.assertEqual(status.duration_seconds, 2.0)
        for changed in ([timestamps[0], None, *timestamps[2:]],
                        [timestamps[0], timestamps[2], timestamps[1], timestamps[3]],
                        [timestamps[0], timestamps[1], timestamps[2], timestamps[3] + "Z"]):
            result = window_status(history([1] * 4, timestamps=changed), window=2)
            self.assertIsNone(result.duration_seconds)

    def test_empty_or_recovered_history_has_no_suspect(self):
        self.assertEqual(window_status(pd.DataFrame()).status, "의심 없음")
        status = window_status(history([1, 0, 0, 0]), window=3)
        self.assertEqual(status.status, "의심 없음")
        self.assertEqual(status.suspect_ratio, 0.0)


if __name__ == "__main__":
    unittest.main()
