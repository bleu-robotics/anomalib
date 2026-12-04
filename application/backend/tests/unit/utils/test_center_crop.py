# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest
import torch
from anomalib.models import Patchcore

from api.endpoints.trainable_models_endpoints import _load_model_metadata  # noqa: PLC2701
from utils.center_crop import get_center_crop, get_input_size, pad_to_full_image, resize_to_input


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


@pytest.mark.parametrize(("architecture", "size"), [("patchcore", (256, 256)), ("dinomaly2", (448, 448))])
def test_gets_input_size(architecture, size):
    assert get_input_size(architecture) == size


@pytest.mark.parametrize("shape", [(480, 640, 3), (480, 640), (256, 256, 3)])
def test_resizes_to_input_size(shape):
    image = np.full(shape, 7, dtype=np.uint8)

    resized = resize_to_input(image, "patchcore")

    assert resized.shape == (256, 256, *shape[2:])
    assert resized.dtype == np.uint8
    assert (resized == 7).all()


def test_resized_image_gets_the_scores_of_training_once_exported():
    """The exported model resizes without antialiasing: on an image resized beforehand, it sees what training saw."""
    pre_processor = Patchcore.configure_pre_processor()
    stripes = np.zeros((960, 1280, 3), dtype=np.uint8)
    stripes[:, ::2] = 255  # details finer than the model's input, which alias without antialiasing

    def tensor(image):
        return torch.from_numpy(image).permute(2, 0, 1)[None].float() / 255

    in_training = pre_processor.transform(tensor(stripes))
    exported = pre_processor.export_transform(tensor(resize_to_input(stripes, "patchcore")))
    exported_unresized = pre_processor.export_transform(tensor(stripes))

    assert torch.allclose(exported, in_training, atol=0.02)
    assert not torch.allclose(exported_unresized, in_training, atol=0.5)
