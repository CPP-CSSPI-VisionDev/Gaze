"""Right-arm gesture detector for GAZE Switch 1.

Adapted from Ryan's original gesture-task.py.
Uses Pose landmarks supplied by the integration program.
"""

from collections import deque
import time


HISTORY_SECONDS = 0.55
TRIGGER_DISTANCE_IN_SHOULDER_WIDTHS = 1.4
MIN_HORIZONTAL_DISPLACEMENT_IN_SHOULDER_WIDTHS = 1.0
COOLDOWN_SECONDS = 1.0


def normalized_distance(first, second):
    """Calculate distance between two Pose landmarks."""
    return (
        (first.x - second.x) ** 2
        + (first.y - second.y) ** 2
    ) ** 0.5


class Switch1Detector:

    def __init__(self):
        self.wrist_history = deque()
        self.cooldown_until = 0.0

    def update(self, points, now, attention_allowed=True):

        # Reset when attention is disabled or no body is detected.
        if not attention_allowed or not points:
            self.wrist_history.clear()
            return False

        # MediaPipe Pose landmark numbers
        left_shoulder = points[11]
        right_shoulder = points[12]
        right_wrist = points[16]

        shoulder_width = normalized_distance(
            left_shoulder,
            right_shoulder
        )

        # Check landmark visibility
        visible_shoulders = min(
            left_shoulder.visibility,
            right_shoulder.visibility
        )

        if (
            shoulder_width <= 0
            or visible_shoulders < 0.5
            or right_wrist.visibility < 0.5
        ):
            self.wrist_history.clear()
            return False

        # Store right wrist position
        self.wrist_history.append(
            (right_wrist.x, right_wrist.y, now)
        )

        # Keep only recent positions
        while (
            self.wrist_history
            and now - self.wrist_history[0][2] > HISTORY_SECONDS
        ):
            self.wrist_history.popleft()

        # Compare current position with earlier positions
        previous = [
            (x, y)
            for x, y, timestamp in self.wrist_history
            if now - timestamp >= 0.20
        ]

        if not previous:
            return False

        max_travel = max(
            (
                (right_wrist.x - x) ** 2
                + (right_wrist.y - y) ** 2
            ) ** 0.5
            for x, y in previous
        )

        max_horizontal_travel = max(
            abs(right_wrist.x - x)
            for x, _ in previous
        )

        gesture_detected = (
            max_travel
            >= shoulder_width
            * TRIGGER_DISTANCE_IN_SHOULDER_WIDTHS
            and max_horizontal_travel
            >= shoulder_width
            * MIN_HORIZONTAL_DISPLACEMENT_IN_SHOULDER_WIDTHS
        )

        if gesture_detected and now >= self.cooldown_until:
            self.cooldown_until = now + COOLDOWN_SECONDS
            self.wrist_history.clear()
            return True

        return False