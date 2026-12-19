"""Squat repetition state machine (independent of camera and ML)."""
from dataclasses import dataclass, field
from time import monotonic

from .config import UP_ANGLE, DOWN_ANGLE

TRACKING_TIMEOUT_SECONDS = 1.0


@dataclass
class SquatCounter:
    up_angle: float = UP_ANGLE
    down_angle: float = DOWN_ANGLE
    count: int = 0
    state: str = "UP"
    reached_bottom: bool = False
    feedback: str = "Stand sideways in the camera"
    _last_valid_at: float | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self):
        if self.down_angle >= self.up_angle:
            raise ValueError("down_angle must be less than up_angle")

    def update(self, angle):
        """Count a rep when returning upright after reaching squat depth.

        Brief gaps preserve progress. Expire stale tracking before processing
        a new measurement, even when the camera delivered no intervening frames.
        """
        now = monotonic()
        if self._last_valid_at is not None and now - self._last_valid_at >= TRACKING_TIMEOUT_SECONDS:
            self.reached_bottom = False
            self.state = "LOST"
            self._last_valid_at = None

        if angle is None or not 0 <= angle <= 180:
            self.feedback = "Move into camera view"
            return self

        self._last_valid_at = now
        if angle > self.up_angle:
            self.state = "UP"
            if self.reached_bottom:
                self.count += 1
                self.reached_bottom = False
            self.feedback = "Ready"
        elif angle < self.down_angle:
            self.state = "DOWN"
            self.reached_bottom = True
            self.feedback = "Good depth!"
        else:
            self.state = "MOVING"
            self.feedback = "Come up" if self.reached_bottom else "Go lower"
        return self
