"""Outcome labelling: did a person engage with the robot?

Engagement rule (from the study design):
  within `response_window` s after a greeting, the person stops inside the
  zone for at least `dwell_s` seconds, or moves at least `approach_m` metres
  closer to the robot.
The same dwell rule also detects spontaneous engagements by people who were
never greeted, which gives the no-greeting baseline its engagements per hour.

A track ends when it has not been seen for `lost_after_s`. Its summary row is
the unit of analysis: one row per passer-by, no identity, no images.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field


@dataclass
class OutcomeParams:
    zone_radius: float = 1.5
    dwell_s: float = 2.0
    approach_m: float = 0.5
    response_window: float = 10.0
    lost_after_s: float = 2.0
    stopped_speed: float = 0.25  # m/s


@dataclass
class TrackRecord:
    track_id: int
    first_t: float
    last_t: float
    min_distance: float = math.inf
    max_facing: float = 0.0
    max_score: float = 0.0
    dwell_s: float = 0.0  # longest continuous stop inside the zone
    greeted: bool = False
    greet_t: float | None = None
    greet_distance: float | None = None
    shadow_greet: bool = False  # baseline would have greeted
    engaged: bool = False
    engaged_after_greeting: bool = False
    response_latency: float | None = None
    _dwell_start: float | None = None

    def summary(self) -> dict:
        d = asdict(self)
        d.pop("_dwell_start")
        d["duration"] = self.last_t - self.first_t
        return d


@dataclass
class OutcomeMonitor:
    p: OutcomeParams = field(default_factory=OutcomeParams)
    tracks: dict = field(default_factory=dict)

    def on_greeting(self, t: float, track_id: int, distance: float, executed: bool) -> None:
        r = self.tracks.get(track_id)
        if r is None:
            return
        if executed:
            r.greeted, r.greet_t, r.greet_distance = True, t, distance
        else:
            r.shadow_greet = True
            r.greet_t, r.greet_distance = t, distance  # shadow reference point

    def update(self, t: float, states: list[dict]) -> list[dict]:
        """Feed the current engagement states; returns summaries of finished tracks."""
        for s in states:
            tid = s["track_id"]
            r = self.tracks.get(tid)
            if r is None:
                r = self.tracks[tid] = TrackRecord(tid, t, t)
            r.last_t = t
            r.min_distance = min(r.min_distance, s["distance"])
            r.max_facing = max(r.max_facing, s["facing"])
            r.max_score = max(r.max_score, s.get("score", 0.0))

            stopped_in_zone = s["distance"] <= self.p.zone_radius and s["speed"] <= self.p.stopped_speed
            if stopped_in_zone:
                if r._dwell_start is None:
                    r._dwell_start = t
                r.dwell_s = max(r.dwell_s, t - r._dwell_start)
            else:
                r._dwell_start = None

            approached = (
                r.greet_distance is not None and r.greet_distance - s["distance"] >= self.p.approach_m
            )
            if not r.engaged and (r.dwell_s >= self.p.dwell_s or approached):
                r.engaged = True
                if r.greeted and t - r.greet_t <= self.p.response_window:
                    r.engaged_after_greeting = True
                    r.response_latency = t - r.greet_t

        finished = []
        for tid in [k for k, r in self.tracks.items() if t - r.last_t > self.p.lost_after_s]:
            finished.append(self.tracks.pop(tid).summary())
        return finished

    def flush(self) -> list[dict]:
        """Close all open tracks (end of session)."""
        out = [r.summary() for r in self.tracks.values()]
        self.tracks.clear()
        return out
