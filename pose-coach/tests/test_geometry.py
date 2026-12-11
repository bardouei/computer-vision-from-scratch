import unittest
from squat_coach.geometry import calculate_angle


class AngleTests(unittest.TestCase):
    def test_right_angle(self):
        self.assertAlmostEqual(calculate_angle((1, 0), (0, 0), (0, 1)), 90)

    def test_straight_angle(self):
        self.assertAlmostEqual(calculate_angle((-1, 0), (0, 0), (1, 0)), 180)

    def test_degenerate_angle(self):
        self.assertIsNone(calculate_angle((0, 0), (0, 0), (1, 0)))

    def test_frame_aspect_ratio_changes_the_correct_knee_state(self):
        from types import SimpleNamespace
        from squat_coach.counter import SquatCounter
        from squat_coach.geometry import knee_angle_for_frame

        hip, knee, ankle = [
            SimpleNamespace(x=x, y=y, visibility=0.9, presence=0.9)
            for x, y in [(0.5, 0.3), (0.5, 0.5), (0.65, 0.53)]
        ]
        angle = knee_angle_for_frame(hip, knee, ankle, 1280, 720)
        self.assertAlmostEqual(angle, 96.42, places=2)
        self.assertEqual(SquatCounter().update(angle).state, "DOWN")
        ankle.visibility = 0.49
        self.assertIsNone(knee_angle_for_frame(hip, knee, ankle, 1280, 720))

    def test_nonfinite_points_have_no_angle(self):
        self.assertIsNone(calculate_angle((float("nan"), 0), (0, 0), (0, 1)))
