"""Shared node entry point with clean Ctrl-C / launch shutdown on Jazzy.

Ctrl-C in a terminal reaches every node twice (once from the terminal, once
forwarded by ros2 launch). The first SIGINT stops spinning; later ones are
ignored so the exit hook (e.g. the logger writing its summary) can finish.
"""
import signal

import rclpy
from rclpy.executors import ExternalShutdownException


def ignore_further_sigint():
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def spin_node(node_cls, on_exit=None):
    rclpy.init()
    node = None
    try:
        node = node_cls()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        ignore_further_sigint()
        if node is not None and on_exit is not None:
            on_exit(node)
        rclpy.try_shutdown()
