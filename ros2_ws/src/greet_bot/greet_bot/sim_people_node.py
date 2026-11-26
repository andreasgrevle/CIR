"""Synthetic passers-by on /people, for development without a camera.

Three kinds of agent walk through a hallway in front of the camera:
  passer     crosses laterally at 0.9-3 m, mostly not facing the camera
  interested walks toward the agent, slows, faces it, stops at ~1 m
  drinker    stops briefly further away (the fountain), then leaves
A passer who is greeted turns and stops with probability `respond_prob`,
so the policies produce different response rates in simulation too.
This tests the pipeline; it is not evidence for the study.
"""
import math
import random
from dataclasses import dataclass

import rclpy
from rclpy.node import Node

from greet_interfaces.msg import Greeting, People, Person
from .ros_util import spin_node


@dataclass
class Agent:
    tid: int
    kind: str
    x: float
    y: float
    vx: float
    vy: float
    facing: float
    t_stop: float = 0.0  # remaining stop time
    stopped: bool = False
    responded: bool = False
    vy_saved: float = 0.0


class SimPeopleNode(Node):
    def __init__(self):
        super().__init__("sim_people")
        self.declare_parameter("rate_hz", 15.0)
        self.declare_parameter("spawn_per_min", 12.0)
        self.declare_parameter("p_interested", 0.25)
        self.declare_parameter("p_drinker", 0.15)
        self.declare_parameter("respond_prob", 0.2)
        self.declare_parameter("seed", 0)
        self.declare_parameter("noise_m", 0.05)
        random.seed(self.get_parameter("seed").value)
        self.agents: list[Agent] = []
        self.next_id = 1
        self.greeted: set[int] = set()
        self.dt = 1.0 / self.get_parameter("rate_hz").value
        self.pub = self.create_publisher(People, "people", 10)
        self.create_subscription(Greeting, "greeting", self.on_greeting, 10)
        self.create_timer(self.dt, self.tick)

    def on_greeting(self, msg: Greeting):
        if msg.executed:
            self.greeted.add(msg.track_id)

    def spawn(self):
        r = random.random()
        side = random.choice([-1.0, 1.0])
        speed = random.uniform(1.0, 1.5)
        pi, pd = self.get_parameter("p_interested").value, self.get_parameter("p_drinker").value
        if r < pi:
            a = Agent(self.next_id, "interested", random.uniform(4.0, 5.0), side * 2.5, -0.8, -side * 0.5, 0.8)
        elif r < pi + pd:
            a = Agent(self.next_id, "drinker", random.uniform(2.8, 3.5), side * 4.0, 0.0, -side * speed, 0.2)
        else:
            a = Agent(self.next_id, "passer", random.uniform(0.9, 3.0), side * 4.0, 0.0, -side * speed, 0.1)
        self.next_id += 1
        self.agents.append(a)

    def step(self, a: Agent):
        d = math.hypot(a.x, a.y)
        if a.kind == "passer" and a.tid in self.greeted and not a.responded:
            a.responded = True
            if random.random() < self.get_parameter("respond_prob").value:
                a.kind, a.facing = "interested", 0.9
                a.vx, a.vy = -0.6, -0.3 * math.copysign(1, a.y)
        if a.kind == "interested":
            if not a.stopped and d <= 1.0:
                a.stopped, a.t_stop, a.vx, a.vy, a.facing = True, random.uniform(3.0, 6.0), 0.0, 0.0, 1.0
            elif a.stopped:
                a.t_stop -= self.dt
                if a.t_stop <= 0:  # leave sideways
                    a.kind, a.vx, a.vy, a.facing = "leaving", 0.3, math.copysign(1.2, a.y or 1), 0.1
            else:
                a.vx *= 0.995  # slow down while approaching
        if a.kind == "drinker" and abs(a.y) < 0.3 and not a.stopped:
            a.stopped, a.t_stop, a.vy_saved, a.vy = True, random.uniform(2.0, 4.0), a.vy, 0.0
        elif a.kind == "drinker" and a.stopped:
            a.t_stop -= self.dt
            if a.t_stop <= 0:
                a.kind, a.vy = "leaving", a.vy_saved
        a.x += a.vx * self.dt
        a.y += a.vy * self.dt

    def tick(self):
        if random.random() < self.get_parameter("spawn_per_min").value / 60.0 * self.dt:
            self.spawn()
        msg = People()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "camera"
        noise = self.get_parameter("noise_m").value
        keep = []
        for a in self.agents:
            self.step(a)
            if abs(a.y) > 4.5 or a.x > 6.0 or a.x < 0.3:
                continue
            keep.append(a)
            x, y = a.x + random.gauss(0, noise), a.y + random.gauss(0, noise)
            p = Person(track_id=a.tid, x=x, y=y, distance=math.hypot(x, y), bearing=math.atan2(y, x))
            p.facing = max(0.0, min(1.0, a.facing + random.gauss(0, 0.05)))
            p.confidence, p.reliable = 0.9, True
            msg.people.append(p)
        self.agents = keep
        self.pub.publish(msg)


def main():
    spin_node(SimPeopleNode)
