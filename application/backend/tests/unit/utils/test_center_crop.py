# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest

from api.endpoints.trainable_models_endpoints import _load_model_metadata  # noqa: PLC2701
from utils.center_crop import get_center_crop, pad_to_full_image


@pytest.mark.parametrize("architecture", ["dinomaly", "dinomaly2"])
def test_pads_anomaly_map_of_cropping_model(architecture):
    """The scores must stay at the position in the image where the model found them."""
    anomaly_map = np.ones((392, 392), dtype=np.float32)
    anomaly_map[10, 300] = 0.5

    padded = pad_to_full_image(anomaly_map, architecture)

    assert padded.shape == (448, 448)
    assert padded[28 + 10, 28 + 300] == 0.5
    np.testing.assert_array_equal(padded[28:-28, 28:-28], anomaly_map)
    assert padded.sum() == anomaly_map.sum()


@pytest.mark.parametrize("architecture", ["patchcore", "padim"])
def test_keeps_anomaly_map_of_other_models(architecture):
    anomaly_map = np.ones((256, 256), dtype=np.float32)
    np.testing.assert_array_equal(pad_to_full_image(anomaly_map, architecture), anomaly_map)


def test_supports_all_trainable_models():
    trainable = [model.id for model in _load_model_metadata().trainable_models]

    cropping = {architecture for architecture in trainable if get_center_crop(architecture) is not None}

    assert cropping == {"dinomaly", "dinomaly2"}
