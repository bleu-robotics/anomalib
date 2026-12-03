# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""The CAD's pose from an image and a region of it.

A pose is refined first on the region's outline (the region says where the part is), then on the image's own edges
(the photo decides the pose), and judged by an edge score: how well the CAD's drawn edges (outline, holes, depth steps)
and the photo's edges match, both ways.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from alignment.cad import CadModel, Guess, fill
from alignment.geometry import angle_between, rodrigues


@dataclass
class Fit:
    R: np.ndarray
    t: np.ndarray
    score: float  # edge score, 0 to 1
    iou: float  # overlap of the CAD's filled silhouette with the region


def _sdf(mask: np.ndarray) -> np.ndarray:
    m = mask.astype(np.uint8)
    return cv2.distanceTransform(m, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)


def _tukey(r: np.ndarray, c: float) -> np.ndarray:
    w = np.zeros_like(r)
    k = np.abs(r) < c
    w[k] = (1 - (r[k] / c) ** 2) ** 2
    return w


class Fitter:
    """Pose refinement in a square crop of the image around a region, `work` pixels wide."""

    def __init__(self, cad: CadModel, mask: np.ndarray, f: float, image: np.ndarray, work: int = 256) -> None:
        self.cad, self.work = cad, work
        h, w = mask.shape
        ys, xs = np.where(mask)
        cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
        self.k = work / (1.35 * max(np.ptp(xs), np.ptp(ys)))
        self.A = np.array([[self.k, 0, work / 2 - self.k * cx], [0, self.k, work / 2 - self.k * cy]])
        self.fw = f * self.k
        self.c = self.A @ np.array([(w - 1) / 2, (h - 1) / 2, 1])
        self.mask = fill(
            cv2.warpAffine(fill(mask).astype(np.float32), self.A, (work, work), flags=cv2.INTER_AREA) > 0.5
        )
        phi = cv2.GaussianBlur(_sdf(self.mask), (0, 0), 0.8)
        self.gx, self.gy = cv2.Sobel(phi, cv2.CV_32F, 1, 0, scale=1 / 8), cv2.Sobel(phi, cv2.CV_32F, 0, 1, scale=1 / 8)
        self.phi = phi
        crop = cv2.warpAffine(image, self.A, (work, work), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
        lab = cv2.cvtColor(cv2.GaussianBlur(crop, (0, 0), 1.0), cv2.COLOR_RGB2LAB).astype(np.float32)
        self.ex = np.stack([cv2.Sobel(lab[..., i], cv2.CV_32F, 1, 0) for i in range(3)])
        self.ey = np.stack([cv2.Sobel(lab[..., i], cv2.CV_32F, 0, 1) for i in range(3)])
        gray = cv2.cvtColor(cv2.GaussianBlur(crop, (0, 0), 1.2), cv2.COLOR_RGB2GRAY)
        self.im_edges = cv2.Canny(gray, 25, 60) > 0
        self.dt_im = cv2.distanceTransform((~self.im_edges).astype(np.uint8), cv2.DIST_L2, 5)

    def render(self, R: np.ndarray, t: np.ndarray, normals: bool = False) -> tuple[np.ndarray, ...]:
        return self.cad.render(R, t, self.fw, self.work, self.work, cx=self.c[0], cy=self.c[1], normals=normals)

    def iou(self, R: np.ndarray, t: np.ndarray) -> float:
        m = fill(self.render(R, t)[0])
        return float((m & self.mask).sum() / max((m | self.mask).sum(), 1))

    def _contour(self, m: np.ndarray, z: np.ndarray, outer: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Points of the outline (outer: holes filled), their outward normals and depths."""
        if outer:
            m = fill(m)
        contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        parts = [c[:, 0] for c in contours if len(c) > 12]
        if not parts:
            return np.zeros((0, 2), int), np.zeros((0, 2)), np.zeros(0)
        p = np.concatenate(parts)
        if len(p) > 700:
            p = p[np.linspace(0, len(p) - 1, 700).astype(int)]
        g = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.5)
        nx, ny = -cv2.Sobel(g, cv2.CV_32F, 1, 0), -cv2.Sobel(g, cv2.CV_32F, 0, 1)
        n = np.stack([nx[p[:, 1], p[:, 0]], ny[p[:, 1], p[:, 0]]], 1)
        length = np.linalg.norm(n, axis=1)
        k = length > 1e-6
        p, n = p[k], n[k] / length[k, None]
        zz = z[p[:, 1], p[:, 0]]
        k = np.isfinite(zz)
        return p[k], n[k], zz[k]

    def _jacobian(self, p: np.ndarray, z: np.ndarray) -> np.ndarray:
        """d(pixel)/d(translation, rotation) for points of the CAD at pixels p and depths z."""
        f = self.fw
        x, y = (p[:, 0] - self.c[0]) / f, (p[:, 1] - self.c[1]) / f
        n = len(z)
        J = np.zeros((n, 2, 6))
        J[:, 0] = np.stack([f / z, np.zeros(n), -f * x / z, -f * x * y, f * (1 + x * x), -f * y], 1)
        J[:, 1] = np.stack([np.zeros(n), f / z, -f * y / z, -f * (1 + y * y), f * x * y, f * x], 1)
        return J

    @staticmethod
    def _step(R: np.ndarray, t: np.ndarray, r: np.ndarray, J: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, ...]:
        """One damped Gauss-Newton step on the weighted residuals r."""
        H = (J * w[:, None]).T @ J
        d = -np.linalg.solve(H + np.diag(np.diag(H)) * 1e-3 + np.eye(6) * 1e-9, (J * w[:, None]).T @ r)
        dR = rodrigues(d[3:])
        return dR @ R, dR @ t + d[:3]

    def on_mask(
        self, R: np.ndarray, t: np.ndarray, iters: int, c0: float = 40.0, c1: float = 6.0
    ) -> tuple[np.ndarray, np.ndarray]:
        """The CAD's filled outline onto the region's."""
        for i in range(iters):
            m, z = self.render(R, t)
            if m.sum() < 50:
                break
            p, _, zz = self._contour(m, z, outer=True)
            x, y = p[:, 0], p[:, 1]
            r = self.phi[y, x].astype(float)
            G = np.stack([self.gx[y, x], self.gy[y, x]], 1)
            J = np.einsum("ni,nij->nj", G, self._jacobian(p.astype(float), zz.astype(float)))
            R, t = self._step(R, t, r, J, _tukey(r, c0 * (c1 / c0) ** (i / max(iters - 1, 1))))
        return R, t

    def on_edges(  # noqa: PLR0914
        self, R: np.ndarray, t: np.ndarray, iters: int = 6, reach: int = 7
    ) -> tuple[np.ndarray, np.ndarray]:
        """The CAD's outline, holes included, onto the image's own edges, searched along its normals."""
        s = np.arange(-reach, reach + 1)
        for i in range(iters):
            m, z = self.render(R, t)
            if m.sum() < 50:
                break
            p, n, zz = self._contour(m, z, outer=False)
            q = p[:, None] + n[:, None] * s[None, :, None]
            qx, qy = q[..., 0].astype(np.float32), q[..., 1].astype(np.float32)
            v = np.zeros(qx.shape, np.float32)
            nx, ny = n[:, :1].astype(np.float32), n[:, 1:].astype(np.float32)
            for ch in range(3):
                gx = cv2.remap(self.ex[ch], qx, qy, cv2.INTER_LINEAR)
                gy = cv2.remap(self.ey[ch], qx, qy, cv2.INTER_LINEAR)
                v += np.abs(gx * nx + gy * ny)
            v *= np.exp(-0.5 * (s / reach * 1.3) ** 2)[None].astype(np.float32)
            j = v.argmax(1)
            rows = np.arange(len(j))
            r = -(s[j]).astype(float)
            strong = v[rows, j] > 18
            jj = np.clip(j, 1, len(s) - 2)  # sub-pixel peak
            a, b, c = v[rows, jj - 1], v[rows, jj], v[rows, jj + 1]
            curvature = a - 2 * b + c
            off = np.where(np.abs(curvature) > 1e-6, 0.5 * (a - c) / (curvature + 1e-9), 0)
            r -= np.clip(off, -1, 1) * (j == jj)
            J = np.einsum("ni,nij->nj", n, self._jacobian(p.astype(float), zz.astype(float)))
            R, t = self._step(R, t, r, J, _tukey(r, max(2.5, reach * (1 - i / iters))) * strong)
        return R, t

    def _drawn(self, R: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The CAD's mask, its depth steps and its creases (normals more than 35 degrees apart) in this view."""
        m, z, n = self.render(R, t, normals=True)
        Z = np.where(m, z, 1e4)
        step, crease = np.zeros(m.shape, bool), np.zeros(m.shape, bool)
        rel = t[2] * 0.012
        for ax in (0, 1):
            dz = np.abs(np.diff(Z, axis=ax))
            a = np.take(n, range(n.shape[ax] - 1), ax)
            b = np.take(n, range(1, n.shape[ax]), ax)
            s = dz > rel
            c = ((a * b).sum(-1) < np.cos(np.radians(35))) & ~s
            pad = [(0, 0), (0, 0)]
            pad[ax] = (0, 1)
            step |= np.pad(s, pad)
            crease |= np.pad(c, pad)
        return m, step, crease

    def edge_score(self, R: np.ndarray, t: np.ndarray, tol: float = 2.5) -> float:
        """F1 of the CAD's depth steps found among the photo's edges, and of the photo's edges inside the part
        explained by the CAD's steps and creases."""
        m, step, crease = self._drawn(R, t)
        if step.sum() < 60:
            return 0.0
        inside = cv2.erode(fill(m).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        outer, inner = step & ~inside, step & inside
        near = self.dt_im <= tol
        p_outer = near[outer].mean() if outer.sum() > 30 else 1.0
        p_inner = near[inner].mean() if inner.sum() > 30 else p_outer
        drawn = cv2.distanceTransform((~(step | crease)).astype(np.uint8), cv2.DIST_L2, 5)
        box = inside & self.im_edges
        recall = (drawn[box] <= tol + 1).mean() if box.sum() > 40 else 1.0
        precision = (p_outer + p_inner) / 2
        return float(2 * precision * recall / max(precision + recall, 1e-6))


def fit_region(
    cad: CadModel,
    mask: np.ndarray,
    f: float,
    image: np.ndarray,
    starts: list[tuple[np.ndarray, np.ndarray]],
    keep: int = 16,
    z_range: tuple[float, float] = (0.0, np.inf),
) -> Fit | None:
    """The best pose for a region: every start refined on the outline, the `keep` best then on the image's edges."""
    F = Fitter(cad, mask, f, image)
    first = []
    for R0, t0 in starts:
        R, t = F.on_mask(R0, t0, 6)
        first.append((F.iou(R, t), R, t))
    first.sort(key=lambda r: -r[0])
    best = None
    for _, R0, t0 in first[:keep]:
        R, t = F.on_mask(R0, t0, 3, 12.0, 4.0)
        R2, t2 = F.on_edges(R, t)
        if not (np.isfinite(R2).all() and np.isfinite(t2).all() and t2[2] > 20):
            R2, t2 = R, t
        if not z_range[0] <= t2[2] <= z_range[1]:
            continue
        fit = Fit(R2, t2, F.edge_score(R2, t2), F.iou(R2, t2))
        if best is None or fit.score > best.score:
            best = fit
    return best


def polish(cad: CadModel, fit: Fit, f: float, image: np.ndarray, work: int = 512) -> Fit:
    """The last refinement, on the edges in a finer crop around the CAD itself."""
    h, w = image.shape[:2]
    m = cad.render(fit.R, fit.t, f * 480 / h, round(w * 480 / h), 480)[0]
    m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    if m.sum() < 100:
        return fit
    F = Fitter(cad, m, f, image, work=work)
    best = Fit(fit.R, fit.t, F.edge_score(fit.R, fit.t), fit.iou)
    for reach, iters in ((10, 6), (5, 8)):
        R, t = F.on_edges(best.R, best.t, iters, reach)
        if np.isfinite(R).all() and np.isfinite(t).all() and t[2] > 20:
            s = F.edge_score(R, t)
            if s >= best.score - 0.01:
                best = Fit(R, t, s, best.iou)
    return best


def within(guess: Guess, R: np.ndarray) -> bool:
    """Whether a pose is within the guess's tolerance of the guess, or of the guess turned upside down."""
    return min(angle_between(R, b) for b in guess.bases()) <= guess.tolerance
