# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""The CAD of a part: rendering by ray casting, and starting poses for a region of an image."""

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import cv2
import numpy as np
import trimesh
from embreex import rtcore_scene
from embreex.mesh_construction import TriangleMesh

from alignment.geometry import FLIP, rodrigues, rotation_to

_POOL = ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 1))


def fill(mask: np.ndarray) -> np.ndarray:
    """The largest outer contour of a mask, its holes filled."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.zeros(mask.shape, np.uint8)
    if contours:
        cv2.drawContours(out, [max(contours, key=cv2.contourArea)], -1, 1, -1)
    return out > 0


@dataclass(frozen=True)
class Guess:
    """How parts are expected to appear, as the CAD seen by the camera, and how far they may be from it."""

    rotation: np.ndarray
    upside_down: bool = True  # parts may also arrive turned 180 degrees about the camera's axis
    tolerance: float = 30.0  # degrees
    spins: tuple[float, ...] = field(default=(-20.0, 0.0, 20.0))  # starting turns about the camera's axis
    distance: float | None = None  # mm from the camera to the part's centre; None: from each region's size
    distance_tolerance: float = 0.15  # share of the distance

    def z_range(self) -> tuple[float, float] | None:
        if self.distance is None:
            return None
        return self.distance * (1 - self.distance_tolerance), self.distance * (1 + self.distance_tolerance)

    def bases(self) -> list[np.ndarray]:
        return [self.rotation, FLIP @ self.rotation] if self.upside_down else [self.rotation]

    def orientations(self) -> list[np.ndarray]:
        """The starting orientations: each base turned by each spin."""
        return [rodrigues([0, 0, np.radians(s)]) @ r for r in self.bases() for s in self.spins]


class CadModel:
    """A mesh in millimetres, centred on its bounding box."""

    def __init__(self, mesh: str | Path | trimesh.Trimesh) -> None:
        m = mesh if isinstance(mesh, trimesh.Trimesh) else trimesh.load(mesh, force="mesh")
        self.vertices = (m.vertices - m.bounds.mean(0)).astype(np.float32)
        self.faces = np.asarray(m.faces)
        self.extent = float(np.max(m.extents))  # mm
        self.diameter = float(np.linalg.norm(m.extents))
        self._scene = rtcore_scene.EmbreeScene()
        TriangleMesh(self._scene, self.vertices[self.faces])
        normals = np.cross(*(self.vertices[self.faces[:, i]] - self.vertices[self.faces[:, 0]] for i in (1, 2)))
        self._normals = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)

    def cast(self, origins: np.ndarray, directions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(distance along each direction, hit triangle or -1); inf where nothing is hit."""
        o, d = np.ascontiguousarray(origins, np.float32), np.ascontiguousarray(directions, np.float32)
        chunks = np.array_split(np.arange(len(o)), _POOL._max_workers)
        out = list(_POOL.map(lambda i: self._scene.run(o[i], d[i], output=1), chunks))
        prim = np.concatenate([r["primID"] for r in out])
        dist = np.where(prim >= 0, np.concatenate([r["tfar"] for r in out]), np.inf)
        return dist, prim

    def render(  # noqa: PLR0913
        self,
        R: np.ndarray,
        t: np.ndarray,
        f: float,
        width: int,
        height: int,
        *,
        cx: float | None = None,
        cy: float | None = None,
        normals: bool = False,
    ) -> tuple[np.ndarray, ...]:
        """(mask, depth[, normals]) of the part at pose (R, t): one ray through every pixel."""
        cx = (width - 1) / 2 if cx is None else cx
        cy = (height - 1) / 2 if cy is None else cy
        u, v = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
        d = np.stack([(u - cx) / f, (v - cy) / f, np.ones_like(u)], -1).reshape(-1, 3)
        origin = (-R.T @ t).astype(np.float32)
        depth, prim = self.cast(np.broadcast_to(origin, d.shape), d @ R.astype(np.float32))  # camera z, as d_z = 1
        depth = depth.reshape(height, width)
        if not normals:
            return np.isfinite(depth), depth
        n = np.where((prim >= 0)[:, None], self._normals[np.maximum(prim, 0)], 0).reshape(height, width, 3)
        return np.isfinite(depth), depth, n

    @cached_property
    def _silhouettes(self) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
        """Filled silhouettes from about 1000 directions, normalised to a grid: (masks, areas, rotations)."""
        grid, size, spins = 96, 160, 24
        f = 1.6 * size
        masks, rotations = [], []
        for d in trimesh.creation.icosphere(subdivisions=2).vertices:  # the camera looks along d
            r0 = rotation_to(d).T
            base = self.render(r0, np.array([0, 0, 1.6 * self.diameter]), f, size, size)[0]
            for k in range(spins):
                turn = cv2.getRotationMatrix2D(((size - 1) / 2,) * 2, -360 * k / spins, 1)
                g = _normalise(
                    cv2.warpAffine(base.astype(np.uint8), turn, (size, size), flags=cv2.INTER_NEAREST) > 0, grid
                )
                if g is not None:
                    masks.append(fill(g).ravel())
                    rotations.append(rodrigues([0, 0, 2 * np.pi * k / spins]) @ r0)
        m = np.array(masks, np.float32)
        return m, m.sum(1), rotations

    def shape_match(self, mask: np.ndarray, rotations: list[np.ndarray] | None = None) -> np.ndarray:
        """Overlap of the region's filled shape with the CAD's silhouettes (the bank's, or at the given rotations)."""
        g = _normalise(fill(mask), 96)
        if g is None:
            return np.zeros(len(rotations) if rotations is not None else len(self._silhouettes[1]))
        gv = g.ravel().astype(np.float32)
        if rotations is None:
            m, area, _ = self._silhouettes
        else:
            size = 160
            m = np.array([
                fill(_normalise(self.render(r, np.array([0, 0, 1.6 * self.diameter]), 1.6 * size, size, size)[0], 96))
                .ravel()
                .astype(np.float32)
                for r in rotations
            ])
            area = m.sum(1)
        inter = m @ gv
        return inter / (area + gv.sum() - inter)

    def place(self, R: np.ndarray, mask: np.ndarray, f: float, z: float | None = None) -> np.ndarray:
        """The translation putting the part, turned by R, over the region: same centre, and at the distance z or,
        without it, the same size in the image."""
        h, w = mask.shape
        ys, xs = np.where(mask)
        c = np.array([(xs.min() + xs.max()) / 2 - (w - 1) / 2, (ys.min() + ys.max()) / 2 - (h - 1) / 2])
        ray = np.array([c[0] / f, c[1] / f, 1.0])
        sample = self.vertices[::7]
        if z is None:
            size = max(np.ptp(xs), np.ptp(ys))
            z = 1.6 * self.diameter
            for _ in range(6):
                p = sample @ R.T + ray * z
                p = p[:, :2] / p[:, 2:] * f
                z *= max(np.ptp(p[:, 0]), np.ptp(p[:, 1])) / size
        t = ray * z
        p = sample @ R.T + t
        p = p[:, :2] / p[:, 2:] * f
        e = c - (p.max(0) + p.min(0)) / 2
        return t + np.array([e[0] * z / f, e[1] * z / f, 0])

    def starts(self, mask: np.ndarray, f: float, top: int = 24) -> list[tuple[np.ndarray, np.ndarray]]:
        """Starting poses without a guess: the silhouettes most like the region's, at least 20 degrees apart."""
        _, _, rotations = self._silhouettes
        overlap = self.shape_match(mask)
        h, w = mask.shape
        ys, xs = np.where(mask)
        ray = np.array([
            ((xs.min() + xs.max()) / 2 - (w - 1) / 2) / f,
            ((ys.min() + ys.max()) / 2 - (h - 1) / 2) / f,
            1,
        ])
        out: list[tuple[np.ndarray, np.ndarray]] = []
        for i in np.argsort(-overlap):
            R = rotation_to(ray) @ rotations[i]
            if any(np.trace(R @ r.T) > 1 + 2 * np.cos(np.radians(20)) for r, _ in out):
                continue
            out.append((R, self.place(R, mask, f)))
            if len(out) >= top:
                break
        return out

    def guided_starts(self, mask: np.ndarray, f: float, guess: Guess) -> list[tuple[np.ndarray, np.ndarray]]:
        """Starting poses from the guess: its orientations, placed over the region, at its distance if it has one."""
        return [(R, self.place(R, mask, f, guess.distance)) for R in guess.orientations()]


def _normalise(mask: np.ndarray, grid: int) -> np.ndarray | None:
    """The mask's bounding square scaled to grid x grid."""
    ys, xs = np.where(mask)
    if len(xs) < 20:
        return None
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    s = 1.08 * max(np.ptp(xs), np.ptp(ys)) + 1
    k = grid / s
    a = np.array([[k, 0, grid / 2 - k * cx], [0, k, grid / 2 - k * cy]])
    return cv2.warpAffine(mask.astype(np.float32), a, (grid, grid), flags=cv2.INTER_AREA) > 0.5
