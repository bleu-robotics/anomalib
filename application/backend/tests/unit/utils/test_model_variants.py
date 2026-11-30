# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch
from anomalib.models import get_model
from lightning.pytorch import Trainer

from services import ModelService
from utils.cuda_inferencer import CudaInferencer
from utils.model_variants import resolve_model_variant

VARIANT = {"use_context_recentering": True}


class FakeDinomalyModel(torch.nn.Module):
    """Dinomaly without the pretrained encoder, which would have to be downloaded."""

    def __init__(self, use_context_recentering: bool) -> None:
        super().__init__()
        self.use_context_recentering = use_context_recentering
        self.bottleneck = torch.nn.ModuleList([torch.nn.Linear(2, 2)])
        self.decoder = torch.nn.ModuleList([torch.nn.Linear(2, 2)])


@pytest.mark.parametrize(
    "architecture, expected",
    [("dinomaly2", ("dinomaly", VARIANT)), ("dinomaly", ("dinomaly", {})), ("padim", ("padim", {}))],
)
def test_resolve_model_variant(architecture, expected):
    assert resolve_model_variant(architecture) == expected


def test_cuda_inference_of_variant():
    with (
        patch("utils.cuda_inferencer._get_model_class_by_name") as mock_get_model_class,
        patch.object(CudaInferencer, "parse_device", return_value=torch.device("cpu")),
    ):
        CudaInferencer(architecture="dinomaly2", ckpt_path="model.ckpt", device="CUDA-0")

    mock_get_model_class.assert_called_once_with("dinomaly")


def test_checkpoint_restores_variant(tmp_path: Path):
    """The arguments of the variant do not change its weights, so they must be stored in the checkpoint."""
    name, model_args = resolve_model_variant("dinomaly2")
    with patch("anomalib.models.image.dinomaly.lightning_model.DinomalyModel") as mock_torch_model:
        mock_torch_model.side_effect = lambda **kwargs: FakeDinomalyModel(kwargs["use_context_recentering"])
        model = get_model(
            name, pre_processor=False, post_processor=False, evaluator=False, visualizer=False, **model_args
        )
        trainer = Trainer(accelerator="cpu", logger=False, enable_checkpointing=False)
        trainer.strategy.connect(model)
        trainer.save_checkpoint(tmp_path / "model.ckpt")

        loaded = type(model).load_from_checkpoint(tmp_path / "model.ckpt")

    assert loaded.model.use_context_recentering is True


def test_export_of_variant(tmp_path: Path):
    with (
        patch("services.model_service.Engine"),
        patch("services.model_service.shutil.make_archive"),
        patch("services.model_service.get_model") as mock_get_model,
    ):
        ModelService._run_export(
            architecture="dinomaly2",
            ckpt_path=tmp_path / "model.ckpt",
            export_parameters=MagicMock(),
            export_zip_path=tmp_path / "model.zip",
        )

    mock_get_model.assert_called_once_with("dinomaly")
