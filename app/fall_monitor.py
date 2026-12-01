"""Small kinematic fall state machine for the local web demo.

This is a transparent heuristic monitor, not a clinical alarm system. It needs a
recent descent before it can confirm a fall, so a person already lying down is
shown as resting rather than treated as a new event.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass
class Observation:
    state: str
    label: str
    torso_angle: float | None
    descent_speed: float | None
    pose_quality: float
    fall_event: bool


class FallMonitor:
    """Track one person's pose over time and emit NORMAL/SUSPECTED/CONFIRMED states."""

    HIPS = (11, 12)
    SHOULDERS = (5, 6)

    def __init__(self):
        self.state = "MONITORING"
        self.previous_hip = None
        self.previous_angle = None
        self.suspected_at = None
        self.quiet_since = None
        self.last_seen = None
        self.event_count = 0

    @staticmethod
    def _center(points, scores, indices, threshold=0.25):
        valid = [i for i in indices if scores[i] >= threshold]
        if not valid:
            return None
        return np.mean(points[valid], axis=0)

    def update(self, timestamp, points=None, scores=None, box=None):
        if points is None or scores is None or box is None:
            return Observation(self.state, "Pose unavailable", None, None, 0.0,
                               self.state == "FALL CONFIRMED")

        points = np.asarray(points, dtype=float)
        scores = np.asarray(scores, dtype=float)
        hip = self._center(points, scores, self.HIPS)
        shoulder = self._center(points, scores, self.SHOULDERS)
        if hip is None or shoulder is None:
            return Observation(self.state, "Low pose confidence", None, None,
                               float(np.mean(scores)), self.state == "FALL CONFIRMED")

        width = max(float(box[2] - box[0]), 1.0)
        height = max(float(box[3] - box[1]), 1.0)
        torso = shoulder - hip
        angle = math.degrees(math.atan2(abs(float(torso[0])), max(abs(float(torso[1])), 1e-6)))
        descent = None
        angle_rate = None
        motion = None
        dt = None
        if self.previous_hip is not None:
            dt = max(timestamp - self.previous_hip[0], 1e-3)
            descent = float((hip[1] - self.previous_hip[1][1]) / dt / height)
            motion = float(np.linalg.norm(hip - self.previous_hip[1]) / dt / height)
        if self.previous_angle is not None and dt:
            angle_rate = (angle - self.previous_angle) / dt

        recent_descent = descent is not None and descent >= 0.65
        rapid_collapse = angle >= 55 and angle_rate is not None and angle_rate >= 35
        if self.state == "MONITORING" and (recent_descent or rapid_collapse):
            self.state = "FALL SUSPECTED"
            self.suspected_at = timestamp
            self.quiet_since = None

        if self.state == "FALL SUSPECTED":
            upright = angle <= 35
            elapsed = timestamp - self.suspected_at
            if upright:
                self.state = "MONITORING"
                self.suspected_at = self.quiet_since = None
            elif elapsed > 6:
                self.state = "MONITORING"
                self.suspected_at = self.quiet_since = None
            elif elapsed >= 1.5 and angle >= 55:
                if motion is not None and motion <= 0.12:
                    if self.quiet_since is None:
                        self.quiet_since = timestamp
                    elif timestamp - self.quiet_since >= 0.8:
                        self.state = "FALL CONFIRMED"
                        self.event_count += 1
                else:
                    self.quiet_since = None

        if self.state == "FALL CONFIRMED" and angle <= 35:
            self.state = "MONITORING"
            self.suspected_at = self.quiet_since = None

        self.previous_hip = (timestamp, hip.copy())
        self.previous_angle = angle
        self.last_seen = timestamp

        if self.state == "FALL CONFIRMED":
            label = "Fall confirmed — check on the person"
        elif self.state == "FALL SUSPECTED":
            label = "Fall suspected — monitoring movement"
        elif angle >= 55:
            label = "Resting / lying posture"
        else:
            label = "Person monitored"
        return Observation(self.state, label, angle, descent, float(np.mean(scores)),
                           self.state == "FALL CONFIRMED")
