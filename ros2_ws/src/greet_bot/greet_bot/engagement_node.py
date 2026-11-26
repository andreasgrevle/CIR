"""Per-track features and engagement score: /people -> /engagement."""
import rclpy
from rclpy.node import Node

from greet_interfaces.msg import Engagement, People, PersonState

from .core.engagement import RuleWeights, make_scorer
from .core.features import FEATURE_NAMES, TrackHistory
from .ros_util import spin_node


def stamp_s(stamp) -> float:
    return stamp.sec + stamp.nanosec * 1e-9


class EngagementNode(Node):
    def __init__(self):
        super().__init__("engagement")
        self.declare_parameter("zone_radius", 1.5)
        self.declare_parameter("window_s", 1.5)
        self.declare_parameter("stale_s", 1.0)  # drop a track history after this long unseen
        self.declare_parameter("model_path", "")  # empty = rule scorer
        for k, v in vars(RuleWeights()).items():
            self.declare_parameter(f"rule.{k}", float(v))

        weights = RuleWeights(**{k: self.get_parameter(f"rule.{k}").value for k in vars(RuleWeights())})
        model_path = self.get_parameter("model_path").value
        self.scorer = make_scorer(model_path, weights)
        self.get_logger().info(f"scorer: {'model ' + model_path if model_path else 'rule'}")

        self.tracks: dict[int, TrackHistory] = {}
        self.pub = self.create_publisher(Engagement, "engagement", 10)
        self.create_subscription(People, "people", self.on_people, 10)

    def on_people(self, msg: People):
        t = stamp_s(msg.header.stamp)
        out = Engagement()
        out.header = msg.header
        for p in msg.people:
            if not p.reliable:
                continue
            h = self.tracks.get(p.track_id)
            if h is None:
                h = self.tracks[p.track_id] = TrackHistory(
                    p.track_id,
                    window_s=self.get_parameter("window_s").value,
                    zone_radius=self.get_parameter("zone_radius").value,
                )
            h.add(t, p.x, p.y, p.distance, p.facing)
            f = h.features()
            s = PersonState(track_id=p.track_id, bearing=p.bearing, score=float(self.scorer.score(f)))
            for k in FEATURE_NAMES:
                setattr(s, k, float(f[k]))
            out.states.append(s)
        stale = self.get_parameter("stale_s").value
        for tid in [k for k, h in self.tracks.items() if t - h.last_t > stale]:
            del self.tracks[tid]
        self.pub.publish(out)


def main():
    spin_node(EngagementNode)
