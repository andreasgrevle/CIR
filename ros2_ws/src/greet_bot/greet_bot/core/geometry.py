"""Monocular person geometry from 2D pose keypoints.

Pure functions, no ROS. Input is one person's COCO-17 keypoints in pixel
coordinates plus per-keypoint confidence, as returned by a YOLO pose model.

Distance comes from a pinhole model: distance = f_px * real_size_m / size_px.
The torso (shoulder midpoint to hip midpoint) is the preferred reference
because its length does not change when the person turns. Shoulder width is
the fallback when the hips are out of frame (person very close).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# COCO-17 keypoint indices
NOSE, L_EYE, R_EYE, L_EAR, R_EAR = 0, 1, 2, 3, 4
L_SHOULDER, R_SHOULDER = 5, 6
L_HIP, R_HIP = 11, 12

# Average adult dimensions in metres. Calibrate on site (see README).
TORSO_LENGTH_M = 0.50
SHOULDER_WIDTH_M = 0.40


@dataclass
class PersonGeometry:
    distance: float  # m, along the camera axis
    bearing: float  # rad, positive = right side of the image
    x: float  # m, forward
    y: float  # m, lateral, positive = right side of the image
    facing: float  # 0..1, 1 = body and face toward the camera
    reliable: bool  # False when no usable size reference was visible


def focal_length_px(image_width: int, horizontal_fov_deg: float) -> float:
    """Focal length in pixels from the camera's horizontal field of view."""
    return (image_width / 2.0) / math.tan(math.radians(horizontal_fov_deg) / 2.0)


def _visible(conf: np.ndarray, idx: int, thr: float) -> bool:
    return bool(conf[idx] >= thr)


def _mid(kp: np.ndarray, a: int, b: int) -> np.ndarray:
    return (kp[a] + kp[b]) / 2.0


def facing_score(kp: np.ndarray, conf: np.ndarray, thr: float = 0.5) -> float:
    """How directly the person faces the camera, 0..1.

    Face term: both eyes and nose visible -> 1, one eye -> 0.5, none -> 0
    (seen from behind). Shoulder term: apparent shoulder width relative to
    torso length, which shrinks when the person is seen from the side.
    """
    eyes = int(_visible(conf, L_EYE, thr)) + int(_visible(conf, R_EYE, thr))
    nose = _visible(conf, NOSE, thr)
    if eyes == 2 and nose:
        face = 1.0
    elif eyes >= 1 or nose:
        face = 0.5
    else:
        face = 0.0

    shoulder = 1.0
    if all(_visible(conf, i, thr) for i in (L_SHOULDER, R_SHOULDER, L_HIP, R_HIP)):
        sw = float(np.linalg.norm(kp[L_SHOULDER] - kp[R_SHOULDER]))
        tl = float(np.linalg.norm(_mid(kp, L_SHOULDER, R_SHOULDER) - _mid(kp, L_HIP, R_HIP)))
        if tl > 1e-6:
            frontal_ratio = SHOULDER_WIDTH_M / TORSO_LENGTH_M
            shoulder = min(1.0, (sw / tl) / frontal_ratio)
    return float(face * shoulder)


def estimate_geometry(
    kp: np.ndarray,
    conf: np.ndarray,
    image_width: int,
    focal_px: float,
    thr: float = 0.5,
    bbox: tuple[float, float, float, float] | None = None,
) -> PersonGeometry:
    """Distance, bearing and facing for one person.

    kp: (17, 2) pixel coordinates; conf: (17,) confidences.
    bbox: (x1, y1, x2, y2) pixels, used for bearing when no shoulder is visible.
    """
    distance = float("nan")
    reliable = False
    if all(_visible(conf, i, thr) for i in (L_SHOULDER, R_SHOULDER, L_HIP, R_HIP)):
        torso_px = float(np.linalg.norm(_mid(kp, L_SHOULDER, R_SHOULDER) - _mid(kp, L_HIP, R_HIP)))
        if torso_px > 1.0:
            distance = focal_px * TORSO_LENGTH_M / torso_px
            reliable = True
    if not reliable and _visible(conf, L_SHOULDER, thr) and _visible(conf, R_SHOULDER, thr):
        # Fallback: shoulder width. Overestimates distance when the person is side-on.
        sw_px = float(np.linalg.norm(kp[L_SHOULDER] - kp[R_SHOULDER]))
        if sw_px > 1.0:
            distance = focal_px * SHOULDER_WIDTH_M / sw_px
            reliable = True

    if _visible(conf, L_SHOULDER, thr) and _visible(conf, R_SHOULDER, thr):
        cx = float(_mid(kp, L_SHOULDER, R_SHOULDER)[0])
    elif bbox is not None:
        cx = (bbox[0] + bbox[2]) / 2.0
    else:
        cx = image_width / 2.0
    bearing = math.atan2(cx - image_width / 2.0, focal_px)

    x = distance * math.cos(bearing) if reliable else float("nan")
    y = distance * math.sin(bearing) if reliable else float("nan")
    return PersonGeometry(distance, bearing, x, y, facing_score(kp, conf, thr), reliable)
