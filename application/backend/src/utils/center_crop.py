# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
from functools import lru_cache

import numpy as np
import torch
from anomalib.models import _get_model_class_by_name  # noqa: PLC2701 - same lookup as `get_model`, which training uses
from torchvision.transforms.v2 import CenterCrop, Compose, Resize
from torchvision.transforms.v2.functional import resize

from utils.model_variants import resolve_model_variant


@lru_cache
def _transforms(architecture: str) -> tuple:
    """Get the steps of the default pre-processor of an architecture, which models are trained with."""
    name, _ = resolve_model_variant(architecture)
    pre_processor = _get_model_class_by_name(name).configure_pre_processor()
    transform = pre_processor.transform if pre_processor is not None else None
    return tuple(transform.transforms if isinstance(transform, Compose) else [transform])


def get_input_size(architecture: str) -> tuple[int, int] | None:
    """Get the (height, width) which images are resized to by a model.

    Returns:
        The resized size, or None if the model does not resize images, or keeps their aspect ratio.
    """
    for step in _transforms(architecture):
        # With a single size, images keep their aspect ratio: the resized size is not known
        if isinstance(step, Resize) and step.size is not None and len(step.size) == 2:
            return (step.size[0], step.size[1])
    return None


def get_center_crop(architecture: str) -> tuple[tuple[int, int], tuple[int, int]] | None:
    """Get the (height, width) which images are resized to, and then cropped to at the center, by a model.

    Returns:
        The resized and the cropped size, or None if the model does not crop images.
    """
    resized = get_input_size(architecture)
    for step in _transforms(architecture):
        if isinstance(step, CenterCrop) and resized is not None:
            cropped = (step.size[0], step.size[1])
            return (resized, cropped) if cropped != resized else None
    return None


def pad_to_full_image(anomaly_map: np.ndarray, architecture: str) -> np.ndarray:
    """Pad the anomaly map of a model which crops images, so that it covers the full image.

    Args:
        anomaly_map: Anomaly map of shape (H, W), which covers the part of the image seen by the model
        architecture: Architecture of the model, e.g. `dinomaly`

    Returns:
        Anomaly map of the full image. The part of the image not seen by the model has a score of 0.
    """
    center_crop = get_center_crop(architecture)
    if center_crop is None:
        return anomaly_map

    padding = []
    for size, resized, cropped in zip(anomaly_map.shape, *center_crop, strict=True):
        total = round(size * (resized / cropped - 1))
        padding.append((total // 2, total - total // 2))
    return np.pad(anomaly_map, padding)


def resize_to_input(image: np.ndarray, architecture: str) -> np.ndarray:
    """Resize an image of shape (H, W, C) or (H, W) to the size a model resizes images to, with antialiasing.

    Models resize images themselves, with antialiasing in training but without once exported, as export formats do not
    support it. Without it, the details of an image much larger than the model's input alias into patterns which raise
    the scores of normal images above the threshold set in training. Resized beforehand, the model's own resize does
    nothing and an image scores as in training.
    """
    size = get_input_size(architecture)
    if size is None or image.shape[:2] == size:
        return image
    channels_first = torch.from_numpy(np.ascontiguousarray(image.reshape(*image.shape[:2], -1))).permute(2, 0, 1)
    resized = resize(channels_first, list(size), antialias=True).permute(1, 2, 0).numpy()
    return resized.reshape(*size, *image.shape[2:])
