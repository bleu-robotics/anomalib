# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest
from pydantic import ValidationError

from pydantic_models.job import RotationAugmentation
from utils.rotation_folder import rotate_image


@pytest.fixture
def fxt_image():
    return np.random.default_rng(0).integers(0, 255, (48, 64, 3), dtype=np.uint8)


def test_rotate_by_180_degrees_is_exact(fxt_image):
    assert np.array_equal(rotate_image(fxt_image, 180), fxt_image[::-1, ::-1])


def test_rotate_keeps_size_and_has_no_empty_corners():
    image = np.full((48, 64, 3), 200, dtype=np.uint8)

    rotated = rotate_image(image, 15)

    assert rotated.shape == image.shape
    assert (rotated == 200).all()


@pytest.mark.parametrize("invalid", [{"max_angle": 0}, {"max_angle": 46}, {"copies": 0}, {"copies": 33}])
def test_invalid_rotation(invalid):
    with pytest.raises(ValidationError):
        RotationAugmentation(**invalid)


@pytest.mark.parametrize("upside_down, centers", [(True, "0° and 180°"), (False, "0°")])
def test_rotation_description(upside_down, centers):
    description = str(RotationAugmentation(upside_down=upside_down))

    assert description == f"8 rotated copies of every training image, within ±15° of {centers}"
