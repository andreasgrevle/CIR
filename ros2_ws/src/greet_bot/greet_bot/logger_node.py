"""Session logging for the field study. One folder per session:

  data/sessions/<YYYYmmdd_HHMMSS>_<policy>/
    meta.json      parameters, start/end time, host
    states.csv     engagement features per track, throttled (training data)
    greetings.csv  every greeting decision, executed or shadow, with features
    tracks.csv     one row per passer-by: greeted?, engaged?, dwell, latency ...

No images and no identities: track IDs restart every session.
"""
import csv
import datetime as dt
import json
import os
import socket

import rclpy
from rclpy.node import Node

from greet_interfaces.msg import Engagement, Greeting

from .core.features import FEATURE_NAMES
from .core.outcome import OutcomeMonitor, OutcomeParams, TrackRecord
from .engagement_node import stamp_s
from .policy_node import state_dict
from .ros_util import spin_node

TRACK_FIELDS = list(TrackRecord(0, 0.0, 0.0).summary().keys())


class LoggerNode(Node):
    def __init__(self):
        super().__init__("logger")
        self.declare_parameter("out_dir", "data/sessions")
        self.declare_parameter("policy", "everyone")
        self.declare_parameter("note", "")  # free text, e.g. "hallway A, rainy, exam week"
        self.declare_parameter("state_rate_hz", 5.0)
        for k, v in vars(OutcomeParams()).items():
            self.declare_parameter(f"outcome.{k}", v)

        self.monitor = OutcomeMonitor(
            OutcomeParams(**{k: self.get_parameter(f"outcome.{k}").value for k in vars(OutcomeParams())})
        )
        policy = self.get_parameter("policy").value
        self.start = dt.datetime.now()
        self.dir = os.path.join(
            self.get_parameter("out_dir").value, f"{self.start:%Y%m%d_%H%M%S}_{policy}"
        )
        os.makedirs(self.dir, exist_ok=True)
        self.meta = {
            "policy": policy,
            "note": self.get_parameter("note").value,
            "host": socket.gethostname(),
            "start": self.start.isoformat(timespec="seconds"),
            "outcome_params": vars(self.monitor.p),
        }
        self._write_meta()

        self._states_f, self.states_w = self._open("states.csv", ["t", "track_id"] + FEATURE_NAMES + ["bearing", "score"])
        self._greet_f, self.greet_w = self._open(
            "greetings.csv", ["t", "track_id", "policy", "executed", "trigger", "score", "distance"] + FEATURE_NAMES
        )
        self._tracks_f, self.tracks_w = self._open("tracks.csv", TRACK_FIELDS)
        self.n_tracks = self.n_greet = self.n_engaged = 0

        self.latest: dict[int, dict] = {}
        self._last_state_t: dict[int, float] = {}
        self.create_subscription(Engagement, "engagement", self.on_engagement, 10)
        self.create_subscription(Greeting, "greeting", self.on_greeting, 10)
        self.create_timer(1.0, self.on_timer)
        self.get_logger().info(f"logging to {self.dir}")

    def _open(self, name, fields):
        f = open(os.path.join(self.dir, name), "w", newline="")
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        return f, w

    def _write_meta(self):
        with open(os.path.join(self.dir, "meta.json"), "w") as f:
            json.dump(self.meta, f, indent=2)

    def on_engagement(self, msg: Engagement):
        t = stamp_s(msg.header.stamp)
        states = [state_dict(s) for s in msg.states]
        period = 1.0 / self.get_parameter("state_rate_hz").value
        for s in states:
            self.latest[s["track_id"]] = s
            if t - self._last_state_t.get(s["track_id"], -1e9) >= period:
                self._last_state_t[s["track_id"]] = t
                self.states_w.writerow({"t": round(t, 3), **s})
        self._write_tracks(self.monitor.update(t, states))

    def on_greeting(self, msg: Greeting):
        t = stamp_s(msg.header.stamp)
        self.monitor.on_greeting(t, msg.track_id, msg.distance, msg.executed)
        row = {
            "t": round(t, 3), "track_id": msg.track_id, "policy": msg.policy, "executed": msg.executed,
            "trigger": msg.trigger, "score": msg.score, "distance": msg.distance,
        }
        row.update({k: v for k, v in self.latest.get(msg.track_id, {}).items() if k in FEATURE_NAMES})
        self.greet_w.writerow(row)
        self.n_greet += int(msg.executed)

    def on_timer(self):
        # Close tracks that disappeared even when no new messages arrive.
        now = self.get_clock().now().nanoseconds * 1e-9
        self._write_tracks(self.monitor.update(now, []))
        for f in (self._states_f, self._greet_f, self._tracks_f):
            f.flush()

    def _write_tracks(self, rows):
        for r in rows:
            self.tracks_w.writerow(r)
            self.n_tracks += 1
            self.n_engaged += int(r["engaged"])

    def close(self):
        self._write_tracks(self.monitor.flush())
        self.meta.update(
            end=dt.datetime.now().isoformat(timespec="seconds"),
            tracks=self.n_tracks, greetings=self.n_greet, engagements=self.n_engaged,
        )
        self._write_meta()
        for f in (self._states_f, self._greet_f, self._tracks_f):
            f.close()
        # print, not get_logger(): the ROS context may already be shut down here
        print(
            f"[logger] session closed: {self.n_tracks} tracks, {self.n_greet} greetings, "
            f"{self.n_engaged} engagements -> {self.dir}",
            flush=True,
        )


def main():
    spin_node(LoggerNode, on_exit=lambda n: n.close())
