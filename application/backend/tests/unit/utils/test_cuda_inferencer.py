# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from anomalib.data import InferenceBatch

from utils.cuda_inferencer import CudaInferencer


class StubModel(torch.nn.Module):
    """Model whose anomaly map is the first channel of its input."""

    def forward(self, batch: torch.Tensor) -> InferenceBatch:
        assert not self.training
        assert torch.is_inference_mode_enabled()
        score = batch.amax(dim=(1, 2, 3))
        return InferenceBatch(
            pred_score=score, pred_label=score > 0.5, anomaly_map=batch[:, :1], pred_mask=batch[:, :1] > 0.5
        )


@pytest.fixture
def fxt_model_class():
    """Mock the model class, and run on CPU instead of CUDA."""
    with (
        patch("utils.cuda_inferencer._get_model_class_by_name") as mock_get_model_class,
        patch.object(CudaInferencer, "parse_device", return_value=torch.device("cpu")),
    ):
        model_class = MagicMock()
        model_class.load_from_checkpoint.return_value = StubModel().train()
        mock_get_model_class.return_value = model_class
        yield model_class


class TestCudaInferencer:
    @pytest.mark.parametrize(
        "device, is_cuda",
        [
            ("cuda", True),
            ("CUDA-0", True),
            ("cuda-12", True),
            ("CPU", False),
            ("GPU.0", False),
            ("xpu-0", False),
            ("cuda-", False),
            ("cuda-0-1", False),
        ],
    )
    def test_is_cuda_device(self, device, is_cuda):
        assert CudaInferencer.is_cuda_device(device) is is_cuda

    @pytest.mark.parametrize("device, index", [("cuda", 0), ("CUDA-0", 0), ("cuda-2", 2)])
    def test_parse_device(self, device, index):
        assert CudaInferencer.parse_device(device) == torch.device("cuda", index)

    def test_parse_device_invalid(self):
        with pytest.raises(ValueError, match="Not a CUDA device"):
            CudaInferencer.parse_device("CPU")

    def test_load(self, fxt_model_class):
        """The checkpoint is loaded without allowing it to execute code."""
        inferencer = CudaInferencer(architecture="padim", ckpt_path="model.ckpt", device="CUDA-0")

        # Compared with the requested device to decide whether a cached model can be used
        assert inferencer.device == "CUDA-0"
        fxt_model_class.load_from_checkpoint.assert_called_once()
        assert fxt_model_class.load_from_checkpoint.call_args.kwargs.get("weights_only", True) is True

    def test_predict(self, fxt_model_class):
        """Predictions are numpy arrays, computed on a normalized batch of shape (1, C, H, W)."""
        inferencer = CudaInferencer(architecture="padim", ckpt_path="model.ckpt", device="CUDA-0")
        image = np.zeros((4, 6, 3), dtype=np.uint8)
        image[1, 2, 0] = 255

        prediction = inferencer.predict(image)

        assert isinstance(prediction.anomaly_map, np.ndarray)
        assert prediction.anomaly_map.squeeze().shape == (4, 6)
        assert prediction.anomaly_map.squeeze()[1, 2] == 1.0
        assert prediction.pred_score.item() == 1.0
        assert prediction.pred_label.item() is True
