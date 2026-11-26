"""Greeting decisions for the active study phase: /engagement -> /greeting."""
import rclpy
from rclpy.node import Node

from greet_interfaces.msg import Engagement, Greeting

from .core.features import FEATURE_NAMES
from .core.policy import GreetingPolicy, PolicyParams
from .engagement_node import stamp_s
from .ros_util import spin_node


def state_dict(s) -> dict:
    d = {k: getattr(s, k) for k in FEATURE_NAMES}
    d.update(track_id=s.track_id, score=s.score, bearing=s.bearing)
    return d


class PolicyNode(Node):
    def __init__(self):
        super().__init__("policy")
        self.declare_parameter("policy", "everyone")  # baseline | everyone | predictive
        for k, v in vars(PolicyParams()).items():
            self.declare_parameter(k, v)
        params = PolicyParams(**{k: self.get_parameter(k).value for k in vars(PolicyParams())})
        self.policy = GreetingPolicy(self.get_parameter("policy").value, params)
        self.get_logger().info(f"policy: {self.policy.mode}")
        self.pub = self.create_publisher(Greeting, "greeting", 10)
        self.create_subscription(Engagement, "engagement", self.on_engagement, 10)

    def on_engagement(self, msg: Engagement):
        states = [state_dict(s) for s in msg.states]
        bearing = {s["track_id"]: s["bearing"] for s in states}
        for d in self.policy.update(stamp_s(msg.header.stamp), states):
            g = Greeting()
            g.header = msg.header
            g.track_id, g.policy, g.executed, g.trigger = d.track_id, d.policy, d.executed, d.trigger
            g.score, g.distance, g.bearing = float(d.score), float(d.distance), float(bearing[d.track_id])
            self.pub.publish(g)
            self.get_logger().info(
                f"{'GREET' if d.executed else 'shadow'} #{d.track_id} at {d.distance:.1f} m "
                f"(score {d.score:.2f}, {d.trigger})"
            )


def main():
    spin_node(PolicyNode)
