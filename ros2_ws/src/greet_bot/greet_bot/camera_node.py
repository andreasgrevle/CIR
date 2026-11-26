"""Publishes webcam (or video file) frames on /camera/image_raw.

Frames stay in memory and are never written to disk. Record only the
derived topics (/people, /engagement, /greeting).
"""
import cv2
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image
from .ros_util import spin_node


class CameraNode(Node):
    def __init__(self):
        super().__init__("camera")
        self.declare_parameter("source", "0")  # camera index or path to a video file
        self.declare_parameter("width", 1280)
        self.declare_parameter("height", 720)
        self.declare_parameter("fps", 15.0)
        self.declare_parameter("loop", True)  # restart video files at the end
        self.declare_parameter("frame_id", "camera")

        src = self.get_parameter("source").value
        self.is_file = not str(src).isdigit()
        self.cap = cv2.VideoCapture(src if self.is_file else int(src))
        if not self.is_file:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.get_parameter("width").value)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.get_parameter("height").value)
        if not self.cap.isOpened():
            raise RuntimeError(
                f"Cannot open camera source {src!r}. On macOS, give the terminal camera access "
                "(System Settings > Privacy & Security > Camera)."
            )
        self.bridge = CvBridge()
        self.pub = self.create_publisher(Image, "camera/image_raw", 2)
        self.frame_id = self.get_parameter("frame_id").value
        self.timer = self.create_timer(1.0 / self.get_parameter("fps").value, self.tick)
        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.get_logger().info(f"camera source={src} {w}x{h}")

    def tick(self):
        ok, frame = self.cap.read()
        if not ok:
            if self.is_file and self.get_parameter("loop").value:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            else:
                self.get_logger().warn("no frame", throttle_duration_sec=5.0)
            return
        msg = self.bridge.cv2_to_imgmsg(frame, encoding="bgr8")
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.frame_id
        self.pub.publish(msg)


def main():
    spin_node(CameraNode, on_exit=lambda n: n.cap.release())
