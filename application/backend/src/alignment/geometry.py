# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Rotations and the pinhole camera.

A pose (R, t) maps a point of the CAD, in millimetres from the centre of its bounding box, to the camera:
x_cam = R x + t. The camera looks along +z, x to the right and y down.
"""

import cv2
import numpy as np

# 180 degrees about the camera's axis: a part turned upside down on a table seen from above
FLIP = np.diag([-1.0, -1.0, 1.0])


def rodrigues(w: np.ndarray) -> np.ndarray:
    """The rotation of angle |w| about the axis w."""
    return cv2.Rodrigues(np.asarray(w, float))[0]


def rotation_to(d: np.ndarray) -> np.ndarray:
    """The shortest rotation bringing +z to the direction d."""
    d = np.asarray(d, float) / np.linalg.norm(d)
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(z, d)
    s = np.linalg.norm(v)
    return np.eye(3) if s < 1e-9 else rodrigues(v / s * np.arctan2(s, z @ d))


def angle_between(a: np.ndarray, b: np.ndarray) -> float:
    """The angle of the rotation taking b to a, in degrees."""
    return float(np.degrees(np.arccos(np.clip((np.trace(a @ b.T) - 1) / 2, -1, 1))))


def project(points: np.ndarray, f: float, width: int, height: int) -> np.ndarray:
    """Pixel coordinates of camera points (N, 3)."""
    return points[:, :2] / points[:, 2:] * f + [(width - 1) / 2, (height - 1) / 2]
