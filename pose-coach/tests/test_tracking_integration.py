import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from squat_coach.counter import SquatCounter
from squat_coach.geometry import knee_angle_for_frame


class TrackingIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.counter = SquatCounter()
        clock_patch = patch("squat_coach.counter.monotonic")
        self.clock = clock_patch.start()
        self.addCleanup(clock_patch.stop)

    def process_frame(self, timestamp, knee_angle, *, low_confidence=None):
        self.clock.return_value = timestamp
        width, height = 1280, 720
        angle = math.radians(knee_angle)
        # Build the joint offsets in pixels, then normalize like MediaPipe.
        offsets = {
            "hip": (0, -120),
            "knee": (0, 0),
            "ankle": (120 * math.sin(angle), -120 * math.cos(angle)),
        }
        landmarks = {
            joint: SimpleNamespace(
                x=0.5 + x / width,
                y=0.5 + y / height,
                visibility=0.9,
                presence=0.9,
            )
            for joint, (x, y) in offsets.items()
        }
        if low_confidence is not None:
            joint, score = low_confidence
            setattr(landmarks[joint], score, 0.49)

        measured_angle = knee_angle_for_frame(
            landmarks["hip"], landmarks["knee"], landmarks["ankle"], width, height
        )
        self.counter.update(measured_angle)
        return measured_angle

    def test_brief_visibility_loss_preserves_pending_repetition(self):
        self.process_frame(0.0, 175)
        self.process_frame(0.25, 85)

        angle = self.process_frame(0.5, 175, low_confidence=("ankle", "visibility"))
        self.assertIsNone(angle)
        self.assertEqual(self.counter.state, "DOWN")
        self.assertEqual(self.counter.count, 0)

        self.process_frame(0.75, 175)
        self.assertEqual(self.counter.state, "UP")
        self.assertEqual(self.counter.count, 1)
        self.process_frame(0.875, 175)
        self.assertEqual(self.counter.count, 1)

    def test_low_confidence_at_depth_cannot_arm_a_repetition(self):
        for joint in ("hip", "knee", "ankle"):
            for score in ("visibility", "presence"):
                with self.subTest(joint=joint, score=score):
                    self.counter = SquatCounter()
                    self.process_frame(0.0, 175)
                    self.process_frame(0.25, 130)
                    angle = self.process_frame(0.5, 85, low_confidence=(joint, score))
                    self.assertIsNone(angle)
                    self.assertEqual(self.counter.state, "MOVING")
                    self.process_frame(0.75, 175)
                    self.assertEqual(self.counter.count, 0)

    def test_prolonged_loss_discards_pending_rep_and_keeps_completed_count(self):
        self.process_frame(0.0, 175)
        self.process_frame(0.25, 85)
        self.process_frame(0.5, 175)
        self.assertEqual(self.counter.count, 1)
        self.process_frame(0.75, 85)

        self.process_frame(1.25, 130, low_confidence=("hip", "presence"))
        self.assertEqual(self.counter.state, "DOWN")
        self.process_frame(1.75, 175, low_confidence=("knee", "visibility"))
        self.assertEqual(self.counter.state, "LOST")
        self.assertEqual(self.counter.count, 1)

        self.process_frame(2.25, 175)
        self.assertEqual(self.counter.state, "UP")
        self.assertEqual(self.counter.count, 1)
        self.process_frame(2.5, 85)
        self.process_frame(2.75, 175)
        self.assertEqual(self.counter.count, 2)

    def test_upright_recovery_after_frame_gap_respects_timeout_boundary(self):
        for gap, expected_count in ((0.999, 1), (1.0, 0), (1.001, 0)):
            with self.subTest(gap=gap):
                self.counter = SquatCounter()
                self.process_frame(0.0, 85)
                self.assertEqual(self.counter.state, "DOWN")
                self.process_frame(gap, 175)
                self.assertEqual(self.counter.state, "UP")
                self.assertEqual(self.counter.count, expected_count)

    def test_intermittent_tracking_during_a_slow_squat_counts_once(self):
        self.process_frame(0.0, 175)
        self.process_frame(0.5, 145)
        self.process_frame(0.75, 125, low_confidence=("hip", "visibility"))
        self.process_frame(1.25, 110)
        self.process_frame(1.5, 95, low_confidence=("knee", "presence"))
        self.process_frame(2.0, 85)
        self.assertEqual(self.counter.state, "DOWN")
        self.assertEqual(self.counter.count, 0)

        self.process_frame(2.25, 110, low_confidence=("ankle", "visibility"))
        self.process_frame(2.75, 125)
        self.process_frame(3.0, 155, low_confidence=("hip", "presence"))
        self.process_frame(3.5, 175)
        self.process_frame(3.75, 175)
        self.assertEqual(self.counter.count, 1)
