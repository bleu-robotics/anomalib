# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
import gc
import re
from pathlib import Path

import numpy as np
import torch
from anomalib.data import ImageBatch, NumpyImageBatch
from anomalib.models import _get_model_class_by_name  # noqa: PLC2701 - same lookup as `get_model`, which training uses
from torchvision.transforms.v2.functional import to_dtype, to_image

from utils.model_variants import resolve_model_variant

CUDA_DEVICE_PATTERN = re.compile(r"cuda(?:-(\d+))?", re.IGNORECASE)


def release_cuda_memory() -> None:
    """Give the GPU memory of models that are no longer referenced back to the system."""
    # Reference cycles would otherwise keep a model in memory until the next garbage collection
    gc.collect()
    if torch.cuda.is_initialized():
        torch.cuda.empty_cache()


class CudaInferencer:
    """Run inference with PyTorch on a CUDA device.

    OpenVINO does not support NVIDIA GPUs, so the model is loaded from its training checkpoint instead of
    its OpenVINO export. The interface matches the one of `OpenVINOInferencer`.

    Args:
        architecture: Architecture of the model, e.g. `patchcore`
        ckpt_path: Path to the checkpoint of the trained model
        device: CUDA device, in the format 'cuda[-<index>]' (case-insensitive)
    """

    def __init__(self, architecture: str, ckpt_path: str | Path, device: str) -> None:
        self.device = device
        self._torch_device = self.parse_device(device)
        # Checkpoints are loaded with `weights_only=True`, i.e. without executing code from the file
        anomalib_model_name, _ = resolve_model_variant(architecture)
        model = _get_model_class_by_name(anomalib_model_name).load_from_checkpoint(
            ckpt_path, map_location=self._torch_device
        )
        self.model = model.eval().to(self._torch_device)

    @staticmethod
    def is_cuda_device(device: str) -> bool:
        """Check whether a device name designates a CUDA device, whether or not it is available."""
        return CUDA_DEVICE_PATTERN.fullmatch(device) is not None

    @staticmethod
    def parse_device(device: str) -> torch.device:
        """Convert a device name, e.g. `CUDA-0`, to a PyTorch device."""
        match = CUDA_DEVICE_PATTERN.fullmatch(device)
        if match is None:
            raise ValueError(f"Not a CUDA device: {device}")
        return torch.device("cuda", int(match.group(1) or 0))

    def predict(self, image: np.ndarray) -> NumpyImageBatch:
        """Run inference on an image of shape (H, W, C)."""
        batch = to_dtype(to_image(image), torch.float32, scale=True).unsqueeze(0).to(self._torch_device)
        with torch.inference_mode():
            predictions = self.model(batch)
        return ImageBatch(image=batch, **predictions._asdict()).to_numpy()
