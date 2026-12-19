import unittest
from unittest.mock import patch

from squat_coach.counter import SquatCounter


class CounterTests(unittest.TestCase):
    def test_complete_repetition(self):
        counter = SquatCounter()
        for angle in (170, 130, 90, 130, 170):
            counter.update(angle)
        self.assertEqual(counter.count, 1)
        self.assertEqual(counter.state, "UP")

    def test_no_count_without_bottom(self):
        counter = SquatCounter()
        for angle in (170, 125, 170):
            counter.update(angle)
        self.assertEqual(counter.count, 0)

    def test_no_double_count(self):
        counter = SquatCounter()
        for angle in (90, 170, 170, 170):
            counter.update(angle)
        self.assertEqual(counter.count, 1)

    def test_short_dropout_preserves_pending_rep(self):
        counter = SquatCounter()
        with patch("squat_coach.counter.monotonic", side_effect=[0, 0.4, 0.99]):
            for angle in (90, None, 170):
                counter.update(angle)
        self.assertEqual(counter.count, 1)

    def test_long_dropout_discards_only_unfinished_rep(self):
        counter = SquatCounter(count=3)
        with patch("squat_coach.counter.monotonic") as clock:
            clock.return_value = 10
            counter.update(90)
            clock.return_value = 10.6
            counter.update(None)
            clock.return_value = 11
            counter.update(float("nan"))
            self.assertFalse(counter.reached_bottom)
            self.assertEqual(counter.state, "LOST")
            self.assertEqual(counter.update(170).count, 3)
            counter.update(90)
            self.assertEqual(counter.update(170).count, 4)

    def test_camera_stall_cannot_complete_a_rep(self):
        counter = SquatCounter()
        with patch("squat_coach.counter.monotonic", side_effect=[10, 12]):
            counter.update(90)
            counter.update(170)
        self.assertEqual(counter.count, 0)
        self.assertEqual(counter.state, "UP")

    def test_continuously_tracked_slow_rep_counts(self):
        counter = SquatCounter()
        with patch("squat_coach.counter.monotonic", side_effect=[0, 0.8, 1.6, 2.4]):
            for angle in (90, 110, 150, 170):
                counter.update(angle)
        self.assertEqual(counter.count, 1)

    def test_invalid_thresholds(self):
        with self.assertRaises(ValueError):
            SquatCounter(up_angle=90, down_angle=100)
