"""Unit tests for the ROS-free core. Run: pixi run test"""
import math

import numpy as np
import pytest

from greet_bot.core.engagement import RuleScorer
from greet_bot.core.features import FEATURE_NAMES, TrackHistory
from greet_bot.core.geometry import (
    L_HIP, L_SHOULDER, NOSE, L_EYE, R_EYE, R_HIP, R_SHOULDER,
    estimate_geometry, focal_length_px,
)
from greet_bot.core.outcome import OutcomeMonitor
from greet_bot.core.policy import GreetingPolicy, PolicyParams

W = 1280
F = focal_length_px(W, 70.0)


def frontal_person(distance, cx=W / 2):
    """Synthetic frontal pose whose torso and shoulders match the reference sizes."""
    torso_px = F * 0.50 / distance
    shoulder_px = F * 0.40 / distance
    kp = np.zeros((17, 2))
    conf = np.zeros(17)
    top = 300.0
    kp[L_SHOULDER] = [cx + shoulder_px / 2, top]
    kp[R_SHOULDER] = [cx - shoulder_px / 2, top]
    kp[L_HIP] = [cx + shoulder_px / 3, top + torso_px]
    kp[R_HIP] = [cx - shoulder_px / 3, top + torso_px]
    kp[NOSE] = [cx, top - 40]
    kp[L_EYE] = [cx + 10, top - 50]
    kp[R_EYE] = [cx - 10, top - 50]
    for i in (L_SHOULDER, R_SHOULDER, L_HIP, R_HIP, NOSE, L_EYE, R_EYE):
        conf[i] = 0.9
    return kp, conf


@pytest.mark.parametrize("d", [1.0, 2.0, 4.0])
def test_distance_from_torso(d):
    kp, conf = frontal_person(d)
    g = estimate_geometry(kp, conf, W, F)
    assert g.reliable
    assert g.distance == pytest.approx(d, rel=1e-6)
    assert g.bearing == pytest.approx(0.0, abs=1e-6)
    assert g.facing == pytest.approx(1.0)


def test_back_view_is_not_facing():
    kp, conf = frontal_person(2.0)
    conf[[NOSE, L_EYE, R_EYE]] = 0.0
    assert estimate_geometry(kp, conf, W, F).facing == 0.0


def test_bearing_sign():
    kp, conf = frontal_person(2.0, cx=W * 0.75)
    assert estimate_geometry(kp, conf, W, F).bearing > 0


def walk(track, t0, d0, v, facing, n=20, dt=0.1):
    """Straight approach (v>0 = toward the robot) along the camera axis."""
    for i in range(n):
        d = d0 - v * i * dt
        track.add(t0 + i * dt, d, 0.0, d, facing)
    return track.features()


def test_features_approach_speed():
    f = walk(TrackHistory(1), 0.0, 4.0, 1.0, 1.0)
    assert set(f) == set(FEATURE_NAMES)
    assert f["approach_speed"] == pytest.approx(1.0, abs=0.05)
    assert f["facing"] == pytest.approx(1.0)


def test_rule_scorer_orders_cases():
    s = RuleScorer()
    interested = walk(TrackHistory(1), 0.0, 3.0, 0.8, 1.0)
    passer = walk(TrackHistory(2), 0.0, 3.0, 0.0, 0.0)
    assert s.score(interested) > 0.6 > s.score(passer)


def state(tid, d, score=0.0, tt=1.0, speed=1.0, facing=0.5):
    return dict(track_id=tid, distance=d, score=score, time_tracked=tt, speed=speed, facing=facing)


def test_everyone_greets_once_in_zone():
    pol = GreetingPolicy("everyone")
    assert pol.update(0.0, [state(1, 2.0)]) == []
    out = pol.update(0.1, [state(1, 1.4)])
    assert len(out) == 1 and out[0].executed
    assert pol.update(0.2, [state(1, 1.0)]) == []


def test_baseline_only_shadows():
    out = GreetingPolicy("baseline").update(0.0, [state(1, 1.0)])
    assert len(out) == 1 and not out[0].executed


def test_predictive_needs_confirmed_score():
    pol = GreetingPolicy("predictive", PolicyParams(threshold=0.6, confirm_updates=3))
    assert pol.update(0.0, [state(1, 3.0, score=0.9)]) == []
    assert pol.update(0.1, [state(1, 2.9, score=0.9)]) == []
    out = pol.update(0.2, [state(1, 2.8, score=0.9)])
    assert len(out) == 1 and out[0].trigger == "score"
    # low-score passer never greeted
    pol2 = GreetingPolicy("predictive")
    for i in range(10):
        assert pol2.update(i * 0.1, [state(2, 1.0, score=0.1)]) == []


def test_cooldown_defers_second_person():
    pol = GreetingPolicy("everyone", PolicyParams(cooldown_s=3.0))
    out = pol.update(0.0, [state(1, 1.0), state(2, 1.2)])
    assert [d.track_id for d in out] == [1]
    assert pol.update(1.0, [state(2, 1.2)]) == []
    assert [d.track_id for d in pol.update(3.5, [state(2, 1.2)])] == [2]


def test_outcome_engaged_after_greeting_by_dwell():
    m = OutcomeMonitor()
    m.update(0.0, [state(1, 2.0)])
    m.on_greeting(0.0, 1, 2.0, executed=True)
    for i in range(1, 40):  # stands still at 1.2 m for ~3.9 s
        m.update(i * 0.1, [state(1, 1.2, speed=0.0)])
    rows = m.update(10.0, [])
    assert len(rows) == 1
    r = rows[0]
    assert r["greeted"] and r["engaged"] and r["engaged_after_greeting"]
    assert r["response_latency"] <= 10.0


def test_outcome_ignored_greeting():
    m = OutcomeMonitor()
    for i in range(20):
        m.update(i * 0.1, [state(1, 1.4, speed=1.2)])
        if i == 5:
            m.on_greeting(0.5, 1, 1.4, executed=True)
    r = m.update(10.0, [])[0]
    assert r["greeted"] and not r["engaged"]
