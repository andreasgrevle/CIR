"""Per-track movement features computed from a short observation history.

The feature vector is the interface between online scoring, logging and
offline training. Change FEATURE_NAMES only together with a retrained model.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

FEATURE_NAMES = [
    "distance",  # m, smoothed
    "approach_speed",  # m/s, positive = moving toward the robot
    "lateral_speed",  # m/s, absolute
    "speed",  # m/s, planar
    "deceleration",  # m/s^2, positive = slowing down
    "facing",  # 0..1, smoothed
    "facing_frac",  # share of the window with facing >= 0.5
    "time_tracked",  # s
    "time_in_zone",  # s, cumulative inside the engagement zone
]


@dataclass
class Observation:
    t: float
    x: float
    y: float
    distance: float
    facing: float


@dataclass
class TrackHistory:
    """Rolling history of one tracked person."""

    track_id: int
    window_s: float = 1.5
    zone_radius: float = 1.5
    obs: deque = field(default_factory=deque)
    first_t: float | None = None
    last_t: float | None = None
    time_in_zone: float = 0.0
    min_distance: float = math.inf
    _prev_speed: float | None = None
    _prev_speed_t: float | None = None

    def add(self, t: float, x: float, y: float, distance: float, facing: float) -> None:
        if self.first_t is None:
            self.first_t = t
        if self.last_t is not None and distance <= self.zone_radius:
            self.time_in_zone += max(0.0, t - self.last_t)
        self.last_t = t
        self.min_distance = min(self.min_distance, distance)
        self.obs.append(Observation(t, x, y, distance, facing))
        while self.obs and t - self.obs[0].t > self.window_s:
            self.obs.popleft()

    def features(self) -> dict[str, float]:
        """Feature dict at the time of the latest observation."""
        o = list(self.obs)
        last = o[-1]
        f = {k: 0.0 for k in FEATURE_NAMES}
        f["distance"] = float(np.mean([p.distance for p in o[-3:]]))
        f["facing"] = float(np.mean([p.facing for p in o]))
        f["facing_frac"] = float(np.mean([p.facing >= 0.5 for p in o]))
        f["time_tracked"] = last.t - (self.first_t or last.t)
        f["time_in_zone"] = self.time_in_zone
        if len(o) >= 3 and o[-1].t - o[0].t > 0.2:
            t = np.array([p.t for p in o]) - o[0].t
            d = np.array([p.distance for p in o])
            x = np.array([p.x for p in o])
            y = np.array([p.y for p in o])
            # Least-squares slopes are less noisy than frame differences.
            vd = float(np.polyfit(t, d, 1)[0])
            vx = float(np.polyfit(t, x, 1)[0])
            vy = float(np.polyfit(t, y, 1)[0])
            speed = math.hypot(vx, vy)
            f["approach_speed"] = -vd
            f["lateral_speed"] = abs(vy)
            f["speed"] = speed
            if self._prev_speed is not None and last.t > self._prev_speed_t:
                f["deceleration"] = (self._prev_speed - speed) / (last.t - self._prev_speed_t)
            self._prev_speed, self._prev_speed_t = speed, last.t
        return f


def feature_vector(f: dict[str, float]) -> list[float]:
    return [float(f[k]) for k in FEATURE_NAMES]
