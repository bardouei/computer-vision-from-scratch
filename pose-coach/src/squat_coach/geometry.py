"""Pure geometry utilities."""
import math


def calculate_angle(a, b, c):
    """Return angle ABC in degrees, or None for degenerate or nonfinite input."""
    ba = (a[0] - b[0], a[1] - b[1])
    bc = (c[0] - b[0], c[1] - b[1])
    length_a, length_c = math.hypot(*ba), math.hypot(*bc)
    if not (0 < length_a < math.inf and 0 < length_c < math.inf):
        return None
    cosine = (ba[0] / length_a) * (bc[0] / length_c) + (ba[1] / length_a) * (bc[1] / length_c)
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def knee_angle_for_frame(hip, knee, ankle, width, height, min_confidence=0.5):
    """Measure the angle in image coordinates, rejecting low-confidence joints."""
    if width <= 0 or height <= 0:
        return None
    points = []
    for landmark in (hip, knee, ankle):
        for score in (getattr(landmark, "visibility", None), getattr(landmark, "presence", None)):
            if score is not None and not min_confidence <= score <= 1:
                return None
        points.append((landmark.x * width, landmark.y * height))
    return calculate_angle(*points)


def to_pixel(landmark, width, height):
    """Convert a normalized MediaPipe landmark into integer drawing coordinates."""
    return int(landmark.x * width), int(landmark.y * height)
