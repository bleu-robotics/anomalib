# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""The part redrawn from a standard camera: every image in the same pose, the background filled.

A pixel of the standard view is a point of the CAD, which the fitted pose puts in the photo. It keeps the photo's colour
when the point is visible in the photo, inside the image, inside the region the segmentation found, and away from the
CAD's outline and through-holes, where the photo's edge pixels mix with the surface behind.
"""

from dataclasses import dataclass
from functools import cached_property

import cv2
import numpy as np

from alignment.cad import CadModel
from alignment.fit import Fit

FILL = (124, 116, 104)  # RGB


@dataclass(frozen=True)
class StandardView:
    """A virtual camera looking at the part at the image centre, the part filling `coverage` of the image."""

    cad: CadModel
    rotation: np.ndarray
    distance: float  # mm, sets the perspective
    size: int = 448
    coverage: float = 0.78
    trim: float = 3.0  # px cut next to the background
    hidden_slope: float = 2.0  # photo px of pose error the visibility test allows for, see `redraw`

    @property
    def t(self) -> np.ndarray:
        return np.array([0.0, 0.0, self.distance])

    @property
    def f(self) -> float:
        return self.coverage * self.size * self.distance / self.cad.extent

    @cached_property
    def _drawn(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(pixels v, u of the part, their camera points (N, 3), the pixels kept after the trim, the CAD's normals at
        these points (N, 3), in the CAD's frame)."""
        m, z, normals = self.cad.render(self.rotation, self.t, self.f, self.size, self.size, normals=True)
        v, u = np.where(m)
        zz = z[v, u]
        c = (self.size - 1) / 2
        points = np.stack([(u - c) / self.f * zz, (v - c) / self.f * zz, zz], 1)
        keep = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5) > self.trim
        return np.stack([v, u]), points, keep, normals[v, u]

    def redraw(  # noqa: PLR0914
        self, image: np.ndarray, fit: Fit, f: float, region: np.ndarray, hidden_tolerance: float | None = 1.0
    ) -> tuple[np.ndarray, np.ndarray]:
        """(the part in the standard view, RGB, the pixels that come from the photo).

        hidden_tolerance: a point is hidden in the photo when the CAD is more than this (mm) in front of it along the
        photo's ray; None: no point is hidden. The tolerance grows with how steeply the photo sees the point's surface,
        by the depth that surface spans over `hidden_slope` photo pixels: a surface seen edge-on is hidden or not
        depending on a fraction of a degree of pose, so it is never hidden, and the redraw is the same from one
        photo of the part to the next (slope-scaled depth bias)."""
        (v, u), points, keep, normals = self._drawn
        h, w = image.shape[:2]
        X = (points - self.t) @ self.rotation @ fit.R.T + fit.t  # standard camera -> CAD -> photo camera
        px = X[:, 0] / X[:, 2] * f + (w - 1) / 2
        py = X[:, 1] / X[:, 2] * f + (h - 1) / 2
        # hidden in the photo: the CAD is nearer along the photo's ray
        if hidden_tolerance is None:
            visible = np.ones(len(X), bool)
        else:
            d = np.stack([(px - (w - 1) / 2) / f, (py - (h - 1) / 2) / f, np.ones_like(px)], 1)
            near, _ = self.cad.cast(np.broadcast_to((-fit.R.T @ fit.t), d.shape), d @ fit.R)
            ray = X / np.linalg.norm(X, axis=1, keepdims=True)
            cos = np.abs(np.einsum("ij,ij->i", normals @ fit.R.T, ray)).clip(1e-6, 1.0)
            slope = np.zeros((self.size, self.size), np.float32)
            slope[v, u] = np.sqrt(1 - cos**2) / cos  # depth change per unit of sideways shift on the surface
            slope = cv2.dilate(slope, np.ones((3, 3), np.uint8))[v, u]  # the steeper side of a crease
            visible = X[:, 2] - near < hidden_tolerance + self.hidden_slope * X[:, 2] / f * slope
        inside = (px >= 0) & (py >= 0) & (px < w) & (py < h)

        # region widened by 2 px at 480 lines, so that the segmentation's own outline does not cut the part
        k = max(1, round(2 * h / 480))
        wide = cv2.dilate(region.astype(np.uint8) * 255, np.ones((2 * k + 1,) * 2, np.uint8))
        source = np.concatenate([image, wide[..., None]], 2)
        shrink = max(1.0, (f / fit.t[2]) / (self.f / self.distance))  # photo pixels per standard pixel
        if shrink > 1.4:
            source = cv2.GaussianBlur(source, (0, 0), 0.45 * shrink)
        mx, my = np.zeros((self.size, self.size), np.float32), np.zeros((self.size, self.size), np.float32)
        mx[v, u], my[v, u] = px, py
        sampled = cv2.remap(source, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[v, u]

        ok = visible & inside & (sampled[:, 3] > 127) & keep[v, u]
        out = np.empty((self.size, self.size, 3), np.uint8)
        out[:] = FILL
        out[v[ok], u[ok]] = sampled[ok, :3]
        valid = np.zeros((self.size, self.size), bool)
        valid[v[ok], u[ok]] = True
        return out, valid

    def to_photo(self, values: np.ndarray, fit: Fit, f: float, width: int, height: int) -> np.ndarray:
        """A map of the standard view (size x size) carried back onto the photo, 0 off the part: each photo pixel of
        the CAD at the fitted pose takes the value of the same point of the CAD in the standard view."""
        m, z = self.cad.render(fit.R, fit.t, f, width, height)
        v, u = np.where(m)
        zz = z[v, u]
        X = np.stack([(u - (width - 1) / 2) / f * zz, (v - (height - 1) / 2) / f * zz, zz], 1)
        X0 = (X - fit.t) @ fit.R @ self.rotation.T + self.t  # photo camera -> CAD -> standard camera
        c = (self.size - 1) / 2
        mx, my = np.full((height, width), -1, np.float32), np.full((height, width), -1, np.float32)
        mx[v, u], my[v, u] = X0[:, 0] / X0[:, 2] * self.f + c, X0[:, 1] / X0[:, 2] * self.f + c
        out = cv2.remap(values.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderValue=0)
        out[~m] = 0
        return out
