"""Person detection, pose and tracking: /camera/image_raw -> /people.

Uses an Ultralytics YOLO pose model with ByteTrack. The weights file
downloads on first run (yolo11n-pose.pt, about 6 MB).
"""
import time

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image

from greet_interfaces.msg import People, Person

from .core.geometry import estimate_geometry, focal_length_px
from .ros_util import spin_node


class PerceptionNode(Node):
    def __init__(self):
        super().__init__("perception")
        self.declare_parameter("model", "yolo11n-pose.pt")
        self.declare_parameter("device", "")  # "" = auto, "mps" on Apple Silicon, "cpu", "cuda:0"
        self.declare_parameter("imgsz", 640)
        self.declare_parameter("det_conf", 0.4)
        self.declare_parameter("kp_conf", 0.5)
        self.declare_parameter("hfov_deg", 70.0)  # horizontal field of view of the webcam
        self.declare_parameter("tracker", "bytetrack.yaml")
        self.declare_parameter("publish_debug", True)
        self.declare_parameter("show_window", False)  # local OpenCV window with the overlay, for demos

        from ultralytics import YOLO  # slow import, keep it out of module import time

        self.model = YOLO(self.get_parameter("model").value)
        self.bridge = CvBridge()
        self.pub = self.create_publisher(People, "people", 10)
        self.debug_pub = self.create_publisher(Image, "perception/debug", 2)
        self.create_subscription(Image, "camera/image_raw", self.on_image, 1)
        self._fps = 0.0

    def on_image(self, msg: Image):
        t0 = time.perf_counter()
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        h, w = frame.shape[:2]
        f_px = focal_length_px(w, self.get_parameter("hfov_deg").value)
        kw = dict(
            persist=True,
            tracker=self.get_parameter("tracker").value,
            classes=[0],
            conf=self.get_parameter("det_conf").value,
            imgsz=self.get_parameter("imgsz").value,
            verbose=False,
        )
        dev = self.get_parameter("device").value
        if dev:
            kw["device"] = dev
        res = self.model.track(frame, **kw)[0]

        out = People()
        out.header = msg.header
        kp_thr = self.get_parameter("kp_conf").value
        if res.boxes is not None and res.boxes.id is not None and res.keypoints is not None:
            ids = res.boxes.id.int().cpu().numpy()
            boxes = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            kps = res.keypoints.xy.cpu().numpy()
            kpc = res.keypoints.conf
            kpc = kpc.cpu().numpy() if kpc is not None else np.ones(kps.shape[:2])
            for tid, box, c, kp, kc in zip(ids, boxes, confs, kps, kpc):
                g = estimate_geometry(kp, kc, w, f_px, kp_thr, tuple(box))
                p = Person()
                p.track_id = int(tid)
                p.distance = float(g.distance)
                p.bearing = float(g.bearing)
                p.x, p.y = float(g.x), float(g.y)
                p.facing = float(g.facing)
                p.confidence = float(c)
                p.reliable = bool(g.reliable)
                p.bbox = [float(box[0] / w), float(box[1] / h), float(box[2] / w), float(box[3] / h)]
                out.people.append(p)
        self.pub.publish(out)

        dt = time.perf_counter() - t0
        self._fps = 0.9 * self._fps + 0.1 * (1.0 / max(dt, 1e-3))
        show = self.get_parameter("show_window").value
        want_topic = self.get_parameter("publish_debug").value and self.debug_pub.get_subscription_count() > 0
        if show or want_topic:
            dbg = self._debug_image(res, out, msg.header)
            if want_topic:
                self.debug_pub.publish(dbg)
            if show:
                cv2.imshow("perception (not recorded)", self.bridge.imgmsg_to_cv2(dbg, "bgr8"))
                cv2.waitKey(1)
        self.get_logger().info(
            f"{len(out.people)} people, {self._fps:.1f} fps", throttle_duration_sec=10.0
        )

    def _debug_image(self, res, people: People, header):
        img = res.plot(boxes=False, labels=False)
        h, w = img.shape[:2]
        for p in people.people:
            x1, y1 = int(p.bbox[0] * w), int(p.bbox[1] * h)
            label = f"#{p.track_id} {p.distance:.1f}m face {p.facing:.1f}"
            cv2.putText(img, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        m = self.bridge.cv2_to_imgmsg(img, encoding="bgr8")
        m.header = header
        return m


def main():
    spin_node(PerceptionNode)
