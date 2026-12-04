# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
from unittest.mock import MagicMock

import numpy as np
import pytest

from alignment.cad import Guess
from alignment.fit import Fit, fit_region, polish, within
from alignment.geometry import FLIP, angle_between, project, rodrigues
from alignment.pipeline import Aligner, Alignment, Status
from alignment.redraw import FILL, StandardView
from alignment.regions import deduplicate

from .conftest import HEIGHT, WIDTH, F, photo

T = np.array([12.0, -8.0, 170.0])


def _fit(cad, guess, R_true):
    image, mask = photo(cad, R_true, T)
    g = Guess(guess)
    fit = fit_region(cad, mask, F, image, cad.guided_starts(mask, F, g), keep=len(g.orientations()))
    return polish(cad, fit, F, image), g


def test_render_has_the_projected_size(cad):
    t = np.array([0.0, 0.0, 200.0])
    m, depth = cad.render(np.eye(3), t, F, WIDTH, HEIGHT)
    projected = project(cad.vertices + t, F, WIDTH, HEIGHT)
    assert abs(m.any(0).sum() - np.ptp(projected[:, 0])) <= 2
    assert abs(m.any(1).sum() - np.ptp(projected[:, 1])) <= 2
    assert depth[m].min() == pytest.approx(200 + cad.vertices[:, 2].min(), abs=0.01)


@pytest.mark.parametrize(("turn", "upside_down"), [(8.0, False), (-12.0, False), (6.0, True)])
def test_fit_recovers_the_pose_near_the_guess(cad, guess, turn, upside_down):
    R_true = rodrigues([0, 0, np.radians(turn)]) @ (FLIP @ guess if upside_down else guess)

    fit, g = _fit(cad, guess, R_true)

    assert angle_between(fit.R, R_true) < 1.5
    assert np.linalg.norm(fit.t - T) < 2.0
    assert within(g, fit.R)


def test_a_pose_beyond_the_tolerance_is_not_within(guess):
    g = Guess(guess, tolerance=30.0)
    assert within(g, rodrigues([0, 0, np.radians(25)]) @ FLIP @ guess)
    assert not within(g, rodrigues([0, 0, np.radians(45)]) @ guess)
    assert not within(Guess(guess, upside_down=False), FLIP @ guess)


def test_redraw_of_the_standard_view_itself_keeps_its_pixels(cad, guess):
    view = StandardView(cad, guess, distance=170.0)
    m, _, n = cad.render(guess, view.t, view.f, view.size, view.size, normals=True)
    image = np.full((view.size, view.size, 3), 150, np.uint8)
    image[m] = (60 + 150 * np.abs(n[m, 2:])).astype(np.uint8)

    out, valid = view.redraw(image, Fit(guess, view.t, 1.0, 1.0), view.f, m)

    assert valid.sum() > 0.6 * m.sum()  # all but the trimmed rim and the depth steps' hidden sides
    assert not (valid & ~m).any()
    np.testing.assert_allclose(out[valid].astype(int), image[valid].astype(int), atol=2)
    assert (out[~valid] == FILL).all()


def _hidden(view, R):
    """Pixels of the part the redraw keeps from a photo at pose R, and those it hides (inside the trim)."""
    image, mask = photo(view.cad, R, T)
    _, valid = view.redraw(image, Fit(R, T, 1.0, 1.0), F, mask)
    (v, u), _, keep, _ = view._drawn
    return valid, ~valid[v, u] & keep[v, u]


@pytest.mark.parametrize("slope", [2.0, 0.0])
def test_redraw_of_faces_seen_edge_on_does_not_flip_with_the_pose(cad, guess, slope):
    view = StandardView(cad, guess, distance=170.0, hidden_slope=slope)
    straight, _ = _hidden(view, np.eye(3))  # the frame's sides are seen exactly edge-on
    tilted, _ = _hidden(view, rodrigues([np.radians(0.4), 0, 0]))
    flipped = (straight ^ tilted).sum()
    if slope:
        assert flipped < 20
    else:  # a fixed depth tolerance: a fraction of a degree hides whole faces
        assert flipped > 500


def test_redraw_still_hides_what_the_part_hides(cad, guess):
    R = rodrigues([np.radians(-40), 0, 0])  # the block on top hides part of the frame
    _, hidden = _hidden(StandardView(cad, guess, distance=170.0), R)
    _, hidden_fixed = _hidden(StandardView(cad, guess, distance=170.0, hidden_slope=0.0), R)
    assert hidden.sum() > 0.85 * hidden_fixed.sum() > 1000


def test_redraw_fills_what_the_region_leaves_out(cad, guess):
    view = StandardView(cad, guess, distance=170.0)
    image, _ = photo(cad, guess, T)
    out, valid = view.redraw(image, Fit(guess, T, 1.0, 1.0), F, np.zeros((HEIGHT, WIDTH), bool))
    assert not valid.any()
    assert (out == FILL).all()


def test_deduplicate_keeps_the_largest_of_overlapping_masks():
    big, inside, apart = (np.zeros((20, 20), bool) for _ in range(3))
    big[2:14, 2:14], inside[4:10, 4:10], apart[15:19, 15:19] = True, True, True
    assert deduplicate([inside, big, apart]) == [1, 2]


def _aligner(cad, guess, regions):
    finder = MagicMock()
    finder.grid.return_value = regions
    finder.box.side_effect = lambda image, box: regions[0]
    return Aligner(
        cad, F, StandardView(cad, guess, 170.0), finder, guess=Guess(guess), z_range=(100, 300), fallback=False
    )


def test_find_then_follow_a_part(cad, guess):
    image, mask = photo(cad, rodrigues([0, 0, 0.1]) @ guess, T)
    aligner = _aligner(cad, guess, [mask])

    found = aligner.find(image)
    followed = aligner.follow(image, found)

    for result in (found, followed):
        assert result.status == Status.ALIGNED
        assert result.image.shape == (448, 448, 3)
        assert result.fit.score >= 0.65
    assert angle_between(followed.fit.R, found.fit.R) < 1.0


def test_find_without_a_region_finds_no_part(cad, guess):
    image, _ = photo(cad, guess, T)
    assert _aligner(cad, guess, []).find(image).status == Status.NO_PART


def test_find_on_a_blank_region_is_not_inspected(cad, guess):
    _, mask = photo(cad, guess, T)
    blank = np.full((HEIGHT, WIDTH, 3), 150, np.uint8)  # the region's shape, but nothing to see in it
    result = _aligner(cad, guess, [mask]).find(blank)
    assert result.status == Status.NOT_INSPECTED
    assert result.image is None


def test_starts_at_the_guessed_distance_and_keeps_poses_within_its_range(cad, guess):
    image, mask = photo(cad, guess, T)  # the part is 170 mm away
    g = Guess(guess, distance=210.0)

    starts = cad.guided_starts(mask, F, g)
    fit = fit_region(cad, mask, F, image, starts, keep=6, z_range=g.z_range())

    assert g.z_range() == pytest.approx((178.5, 241.5))
    assert all(t[2] == pytest.approx(210.0, abs=0.5) for _, t in starts)
    assert fit is None


def test_to_photo_carries_a_map_of_the_aligned_view_back_onto_the_part(cad, guess):
    view = StandardView(cad, guess, distance=170.0)
    near = T * np.array([1, 1, 0.5])  # close to the camera: more part pixels than OpenCV's 32767 per dimension
    image, mask = photo(cad, guess, near)
    fit = Fit(guess, near, 1.0, 1.0)
    _, valid = view.redraw(image, fit, F, mask)

    back = view.to_photo(valid.astype(np.float32), fit, F, WIDTH, HEIGHT)

    assert mask.sum() > 32767
    assert back.shape == (HEIGHT, WIDTH)
    assert (back[~mask] == 0).all()
    assert (back[mask] > 0.5).mean() > 0.8  # all but the trimmed rim


@pytest.mark.parametrize(("mask_with_region", "kept"), [(False, 1.0), (True, 0.5)])
def test_the_cad_alone_decides_what_is_the_part_unless_asked(cad, guess, mask_with_region, kept):
    image, mask = photo(cad, guess, T)
    half = mask.copy()
    half[:, : WIDTH // 2 + 12] = False  # SAM missed the left of the part
    aligner = _aligner(cad, guess, [half])
    aligner.mask_with_region = mask_with_region

    result = aligner._finish(image, Fit(guess, T, 1.0, 1.0), [half], {})
    full = aligner._finish(image, Fit(guess, T, 1.0, 1.0), [mask], {})

    assert result.valid.sum() / full.valid.sum() == pytest.approx(kept, abs=0.2)


def test_follow_recovers_a_part_moved_since_the_last_frame(cad, guess):
    R_true = rodrigues([0, 0, 0.1]) @ guess
    image, mask = photo(cad, R_true, T)
    moved = Alignment(
        Status.ALIGNED, Fit(rodrigues([0.06, -0.08, 0.1]) @ R_true, T + np.array([6.0, -5.0, 4.0]), 1.0, 1.0)
    )

    result = _aligner(cad, guess, [mask]).follow(image, moved)

    assert result.status == Status.ALIGNED
    assert angle_between(result.fit.R, R_true) < 1.5
    assert np.linalg.norm(result.fit.t - T) < 2.0
