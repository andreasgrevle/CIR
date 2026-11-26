"""The agent's embodiment: an animated face on screen plus a spoken greeting.

- Eyes follow the person most likely to engage (or the person being greeted).
- On an executed /greeting: smile, show the greeting text, speak it.
- Idle: slow look-around and blinking, so the agent reads as present.

pygame must own the main thread (macOS requirement), so this node runs its
own loop and calls rclpy.spin_once() each frame.
"""
import math
import random
import shutil
import subprocess
import sys
import time

import pygame
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node

from greet_interfaces.msg import Engagement, Greeting

from .ros_util import ignore_further_sigint

BG = (24, 28, 38)
EYE = (240, 240, 235)
PUPIL = (20, 20, 25)
ACCENT = (255, 196, 64)


def speak(text: str, voice: str) -> None:
    """Non-blocking TTS: macOS `say`, Linux `espeak-ng`, otherwise silent."""
    if sys.platform == "darwin" and shutil.which("say"):
        cmd = ["say"] + (["-v", voice] if voice else []) + [text]
    elif shutil.which("espeak-ng"):
        cmd = ["espeak-ng", "-v", "es", text]
    else:
        return
    subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


class FaceNode(Node):
    def __init__(self):
        super().__init__("face")
        self.declare_parameter("width", 900)
        self.declare_parameter("height", 540)
        self.declare_parameter("fullscreen", False)
        self.declare_parameter("greeting_text", "¡Hola!")
        self.declare_parameter("speak", True)
        self.declare_parameter("voice", "Monica")  # macOS Spanish (Spain) voice
        self.declare_parameter("mirror_gaze", True)  # screen faces the same way as the camera
        self.declare_parameter("greet_duration", 2.5)

        self.states = []
        self.greet_until = 0.0
        self.greet_track = None
        self.create_subscription(Engagement, "engagement", self.on_engagement, 10)
        self.create_subscription(Greeting, "greeting", self.on_greeting, 10)

    def on_engagement(self, msg: Engagement):
        self.states = list(msg.states)

    def on_greeting(self, msg: Greeting):
        if not msg.executed:
            return
        self.greet_track = msg.track_id
        self.greet_until = time.monotonic() + self.get_parameter("greet_duration").value
        if self.get_parameter("speak").value:
            speak(self.get_parameter("greeting_text").value, self.get_parameter("voice").value)

    def target_bearing(self):
        """Bearing to look at, or None when nobody is around."""
        if not self.states:
            return None
        if time.monotonic() < self.greet_until:
            for s in self.states:
                if s.track_id == self.greet_track:
                    return s.bearing
        best = max(self.states, key=lambda s: s.score)
        return best.bearing


def run(node: FaceNode):
    w, h = node.get_parameter("width").value, node.get_parameter("height").value
    pygame.init()
    flags = pygame.FULLSCREEN if node.get_parameter("fullscreen").value else 0
    screen = pygame.display.set_mode((0, 0) if flags else (w, h), flags)
    w, h = screen.get_size()
    pygame.display.set_caption("Should I say hello?")
    font = pygame.font.SysFont(None, int(h * 0.16))
    clock = pygame.time.Clock()

    gaze = 0.0  # -1..1, smoothed horizontal pupil offset
    next_blink, blink_until = time.monotonic() + 3.0, 0.0
    wander, next_wander = 0.0, 0.0
    sign = -1.0 if node.get_parameter("mirror_gaze").value else 1.0

    while rclpy.ok():
        rclpy.spin_once(node, timeout_sec=0.0)
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key in (pygame.K_ESCAPE, pygame.K_q)):
                return
        now = time.monotonic()
        b = node.target_bearing()
        if b is None:
            if now > next_wander:
                wander, next_wander = random.uniform(-0.6, 0.6), now + random.uniform(2.0, 5.0)
            target = wander
        else:
            target = max(-1.0, min(1.0, sign * math.sin(b) * 2.5))
        gaze += (target - gaze) * 0.15
        if now > next_blink:
            blink_until, next_blink = now + 0.12, now + random.uniform(2.5, 6.0)
        greeting = now < node.greet_until

        screen.fill(BG)
        eye_w, eye_h = int(w * 0.16), int(h * 0.36)
        openness = 0.08 if now < blink_until else 1.0
        for cx in (int(w * 0.33), int(w * 0.67)):
            cy = int(h * 0.42)
            eh = max(4, int(eye_h * openness))
            pygame.draw.ellipse(screen, EYE, (cx - eye_w // 2, cy - eh // 2, eye_w, eh))
            if openness > 0.5:
                px = cx + int(gaze * eye_w * 0.2)
                pygame.draw.circle(screen, PUPIL, (px, cy), int(eye_w * 0.22))
        mouth = pygame.Rect(int(w * 0.38), int(h * 0.68), int(w * 0.24), int(h * 0.14))
        if greeting:
            pygame.draw.arc(screen, ACCENT, mouth, math.pi, 2 * math.pi, 8)
            txt = font.render(node.get_parameter("greeting_text").value, True, ACCENT)
            screen.blit(txt, txt.get_rect(center=(w // 2, int(h * 0.12))))
        else:
            pygame.draw.line(screen, EYE, (mouth.left + 20, mouth.centery), (mouth.right - 20, mouth.centery), 6)
        pygame.display.flip()
        clock.tick(30)


def main():
    rclpy.init()
    node = FaceNode()
    try:
        run(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        ignore_further_sigint()
        pygame.quit()
        rclpy.try_shutdown()
