"""Greeting policies, one per study phase.

baseline   : never greets. Logs a shadow decision when the greet-everyone rule
             would have fired, so phases can be compared on the same trigger.
everyone   : greets each person once, when they first enter the engagement zone.
predictive : greets each person once, when the engagement score stays above the
             threshold for `confirm_updates` consecutive updates, before they reach
             the robot.
"""
from __future__ import annotations

from dataclasses import dataclass, field

POLICIES = ("baseline", "everyone", "predictive")


@dataclass
class PolicyParams:
    zone_radius: float = 1.5  # m, Hall's social distance
    max_greet_distance: float = 3.5  # m, predictive may greet earlier than the zone
    min_track_time: float = 0.5  # s, ignore flicker tracks
    threshold: float = 0.6  # predictive score threshold
    confirm_updates: int = 3
    cooldown_s: float = 3.0  # global, robot is busy greeting


@dataclass
class Decision:
    t: float
    track_id: int
    policy: str
    executed: bool  # False = shadow decision (baseline)
    score: float
    distance: float
    trigger: str  # "zone" | "score"


@dataclass
class GreetingPolicy:
    mode: str
    p: PolicyParams = field(default_factory=PolicyParams)
    greeted: set = field(default_factory=set)
    _streak: dict = field(default_factory=dict)
    _last_greet_t: float = -1e9

    def __post_init__(self):
        if self.mode not in POLICIES:
            raise ValueError(f"policy must be one of {POLICIES}, got {self.mode!r}")

    def update(self, t: float, states: list[dict]) -> list[Decision]:
        """states: dicts with track_id, score and the FEATURE_NAMES keys."""
        out: list[Decision] = []
        live = {s["track_id"] for s in states}
        self._streak = {k: v for k, v in self._streak.items() if k in live}
        # Closest candidates first, so the robot greets the most imminent person.
        for s in sorted(states, key=lambda s: s["distance"]):
            tid = s["track_id"]
            if tid in self.greeted or s["time_tracked"] < self.p.min_track_time:
                continue
            in_zone = s["distance"] <= self.p.zone_radius
            if s["score"] >= self.p.threshold:
                self._streak[tid] = self._streak.get(tid, 0) + 1
            else:
                self._streak[tid] = 0

            if self.mode in ("baseline", "everyone"):
                fire, trigger = in_zone, "zone"
            else:
                fire = (
                    self._streak[tid] >= self.p.confirm_updates
                    and s["distance"] <= self.p.max_greet_distance
                )
                trigger = "score"
            if not fire:
                continue
            executed = self.mode != "baseline"
            if executed and t - self._last_greet_t < self.p.cooldown_s:
                continue  # try again on the next update
            self.greeted.add(tid)
            if executed:
                self._last_greet_t = t
            out.append(Decision(t, tid, self.mode, executed, s["score"], s["distance"], trigger))
        return out
