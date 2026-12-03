# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""A synthetic part, a frame with a through-hole and a tab, and images of it on a plain background."""

import numpy as np
import pytest
import trimesh

from alignment.cad import CadModel
from alignment.geometry import rotation_to

F, WIDTH, HEIGHT = 616.0, 640, 480


def _box(extents: tuple[float, float, float], centre: tuple[float, float, float]) -> trimesh.Trimesh:
    return trimesh.creation.box(extents=extents, transform=trimesh.transformations.translation_matrix(centre))


@pytest.fixture(scope="session")
def cad() -> CadModel:
    parts = [
        _box((60, 8, 10), (0, -16, 0)),  # frame around a 44 x 24 mm hole
        _box((60, 8, 10), (0, 16, 0)),
        _box((8, 24, 10), (-26, 0, 0)),
        _box((8, 24, 10), (26, 0, 0)),
        _box((14, 10, 6), (37, 12, 2)),  # a tab on one corner: no symmetry
        _box((10, 10, 16), (-18, 12, 8)),  # a block on top, for depth steps
    ]
    return CadModel(trimesh.util.concatenate(parts))


@pytest.fixture(scope="session")
def guess() -> np.ndarray:
    """Seen from above, tilted by 20 degrees."""
    return rotation_to([0.0, np.sin(np.radians(20)), np.cos(np.radians(20))]).T


def photo(cad: CadModel, R: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(RGB image of the part, shaded by its faces' orientation, on a plain dark background; its mask)."""
    m, _, n = cad.render(R, t, F, WIDTH, HEIGHT, normals=True)
    light = R.T @ np.array([0.3, -0.5, -0.8])
    shade = 50 + 170 * np.abs(n @ (light / np.linalg.norm(light)))
    image = np.full((HEIGHT, WIDTH, 3), 25, np.uint8)
    image[m] = np.clip(shade[m], 0, 255).astype(np.uint8)[:, None]
    return image, m
