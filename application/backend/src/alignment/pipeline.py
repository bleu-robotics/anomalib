# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Find a part in an image, or follow it from its last pose, and redraw it from the standard camera."""

import time
from dataclasses import dataclass, field
from enum import StrEnum

import cv2
import numpy as np

from alignment.cad import CadModel, Guess
from alignment.fit import Fit, Fitter, fit_region, polish, within
from alignment.redraw import StandardView
from alignment.regions import RegionFinder


class Status(StrEnum):
    ALIGNED = "aligned"
    NOT_INSPECTED = "not_inspected"  # a pose was found, but the CAD does not match the image well enough
    NO_PART = "no_part"  # no region could hold the part


@dataclass
class Alignment:
    status: Status
    fit: Fit | None = None
    region: np.ndarray | None = None  # the region closest to the fitted CAD
    image: np.ndarray | None = None  # the part from the standard camera, when aligned
    valid: np.ndarray | None = None  # its pixels that come from the photo
    times: dict[str, float] = field(default_factory=dict)  # seconds per step
    searched_all: bool = False  # nothing near the guess: every orientation was tried


class Aligner:
    def __init__(  # noqa: PLR0913
        self,
        cad: CadModel,
        f: float,
        view: StandardView,
        regions: RegionFinder,
        *,
        guess: Guess | None = None,
        min_score: float = 0.65,
        z_range: tuple[float, float] = (0.0, np.inf),
        fallback: bool = True,
        mask_with_region: bool = False,
    ) -> None:
        """f: the camera's focal length in pixels; z_range: the working distance in mm, unless the guess has one;
        fallback: search every orientation when no pose near the guess is good enough; mask_with_region: also fill
        what the region found by SAM leaves out of the part in the redraw."""
        self.cad, self.f, self.view, self.regions, self.guess = cad, f, view, regions, guess
        self.min_score, self.fallback, self.mask_with_region = min_score, fallback, mask_with_region
        self.z_range = (guess.z_range() if guess is not None else None) or z_range

    def _usable(self, mask: np.ndarray) -> bool:
        h = mask.shape[0]
        return mask.sum() >= 1500 * (h / 480) ** 2 and mask.mean() <= 0.5

    def _search(self, image: np.ndarray, regions: list[np.ndarray], guided: bool) -> Fit | None:
        best = None
        for mask in regions:
            if guided and self.guess is not None:
                starts, keep = self.cad.guided_starts(mask, self.f, self.guess), len(self.guess.orientations())
            else:
                starts, keep = self.cad.starts(mask, self.f), 16
            fit = fit_region(self.cad, mask, self.f, image, starts, keep, self.z_range)
            if fit is None or (guided and self.guess is not None and not within(self.guess, fit.R)):
                continue
            if best is None or fit.score > best.score:
                best = fit
        return best

    def find(self, image: np.ndarray) -> Alignment:
        """Align a part anywhere in an RGB image."""
        times: dict[str, float] = {}
        t0 = time.perf_counter()
        regions = [m for m in self.regions.grid(image) if self._usable(m)]
        times["regions"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        fit = self._search(image, regions, guided=self.guess is not None)
        searched_all = self.guess is not None and self.fallback and (fit is None or fit.score < self.min_score)
        if searched_all:
            fit = self._search(image, regions, guided=False)
        times["fit"] = time.perf_counter() - t0
        result = self._finish(image, fit, regions, times)
        result.searched_all = searched_all
        return result

    def follow(self, image: np.ndarray, last: Alignment) -> Alignment:
        """Align the part of the last alignment in the next frame, starting from its pose."""
        if last.fit is None:
            raise ValueError("Only an alignment with a pose can be followed")
        times: dict[str, float] = {}
        h, w = image.shape[:2]
        t0 = time.perf_counter()
        m = self.cad.render(last.fit.R, last.fit.t, self.f, w, h)[0]
        ys, xs = np.where(m)
        if len(xs) == 0:
            return Alignment(Status.NO_PART, times=times)
        pad = 0.12 * max(np.ptp(xs), np.ptp(ys))
        box = (max(0, xs.min() - pad), max(0, ys.min() - pad), min(w - 1, xs.max() + pad), min(h - 1, ys.max() + pad))
        region = self.regions.box(image, box)
        times["regions"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        # refined from the last pose as a start of the search is: on the region's outline, then on the edges
        fit = (
            fit_region(self.cad, region, self.f, image, [(last.fit.R, last.fit.t)], 1, self.z_range)
            if (region.sum() >= 50)
            else None
        )
        times["fit"] = time.perf_counter() - t0
        return self._finish(image, fit or last.fit, [region], times)

    def _finish(self, image: np.ndarray, fit: Fit | None, regions: list[np.ndarray], times: dict) -> Alignment:
        if fit is None:
            return Alignment(Status.NO_PART, times=times)
        t0 = time.perf_counter()
        fit = polish(self.cad, fit, self.f, image)
        region = max(regions, key=lambda m: self._overlap(m, fit))
        # the edge score the 0.65 limit was set on: in a crop around the region, as during the search
        fit.score = Fitter(self.cad, region, self.f, image).edge_score(fit.R, fit.t)
        times["polish"] = time.perf_counter() - t0
        if fit.score < self.min_score or not self.z_range[0] <= fit.t[2] <= self.z_range[1]:
            return Alignment(Status.NOT_INSPECTED, fit, region, times=times)
        t0 = time.perf_counter()
        # the CAD alone says what is the part: SAM's outline would grey real part pixels where it misses them
        mask = region if self.mask_with_region else np.ones(image.shape[:2], bool)
        out, valid = self.view.redraw(image, fit, self.f, mask)
        times["redraw"] = time.perf_counter() - t0
        return Alignment(Status.ALIGNED, fit, region, out, valid, times)

    def _overlap(self, mask: np.ndarray, fit: Fit) -> float:
        """IoU of a region with the CAD at the fitted pose, at 480 lines."""
        h, w = mask.shape
        c = self.cad.render(fit.R, fit.t, self.f * 480 / h, round(w * 480 / h), 480)[0]
        q = cv2.resize(mask.astype(np.uint8), (c.shape[1], c.shape[0]), interpolation=cv2.INTER_AREA) > 0
        return float((c & q).sum() / max((c | q).sum(), 1))
