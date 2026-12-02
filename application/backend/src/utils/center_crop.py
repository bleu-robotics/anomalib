# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
from functools import lru_cache

import numpy as np
from anomalib.models import _get_model_class_by_name  # noqa: PLC2701 - same lookup as `get_model`, which training uses
from torchvision.transforms.v2 import CenterCrop, Compose, Resize

from utils.model_variants import resolve_model_variant


@lru_cache
def get_center_crop(architecture: str) -> tuple[tuple[int, int], tuple[int, int]] | None:
    """Get the (height, width) which images are resized to, and then cropped to at the center, by a model.

    Models are trained with the default pre-processor of their architecture.

    Returns:
        The resized and the cropped size, or None if the model does not crop images.
    """
    name, _ = resolve_model_variant(architecture)
    pre_processor = _get_model_class_by_name(name).configure_pre_processor()
    transform = pre_processor.transform if pre_processor is not None else None
    transforms = transform.transforms if isinstance(transform, Compose) else [transform]

    resized: tuple[int, int] | None = None
    for step in transforms:
        # With a single size, images keep their aspect ratio: the resized size is not known
        if isinstance(step, Resize) and step.size is not None and len(step.size) == 2:
            resized = (step.size[0], step.size[1])
        elif isinstance(step, CenterCrop) and resized is not None:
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
