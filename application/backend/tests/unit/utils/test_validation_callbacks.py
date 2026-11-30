# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
from pathlib import Path

import pytest
import torch
from anomalib import LearningType
from lightning.pytorch import LightningModule, Trainer
from torch.utils.data import DataLoader

from pydantic_models.job import TrainingOptions
from utils.validation_callbacks import BestModelCheckpoint, ValidationCallbacks


class ScriptedModel(LightningModule):
    """Model with given validation scores, whose weight is the number of the last trained epoch."""

    learning_type = LearningType.ONE_CLASS

    def __init__(self, scores: list[float]) -> None:
        super().__init__()
        self.scores = scores
        self.epoch = torch.nn.Parameter(torch.tensor(-1.0))

    @classmethod
    def checkpoint_safe_globals(cls) -> tuple:
        return ()

    def training_step(self, batch: torch.Tensor) -> torch.Tensor:
        return (self.epoch * 0 + batch * 0).sum()

    def on_train_epoch_start(self) -> None:
        with torch.no_grad():
            self.epoch.fill_(float(self.current_epoch))

    def validation_step(self, batch: torch.Tensor) -> None:
        self.log("score", self.scores[self.current_epoch], batch_size=len(batch))

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.SGD(self.parameters(), lr=0.0)


def fit(scores: list[float], root: Path) -> tuple[ScriptedModel, BestModelCheckpoint]:
    model, checkpoint = ScriptedModel(scores), BestModelCheckpoint(monitor="score")
    loader = DataLoader(torch.zeros(2, 1))
    trainer = Trainer(
        accelerator="cpu",
        max_epochs=len(scores),
        default_root_dir=root,
        callbacks=[checkpoint],
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
    )
    trainer.fit(model, loader, loader)
    return model, checkpoint


@pytest.mark.parametrize(
    "scores, best_epoch",
    [
        ([0.5, 0.9, 0.7], 1),
        ([0.5, 0.9, 0.9, 0.7], 2),  # the most trained one among the best
        ([0.5, 0.6, 0.7], 2),
        ([0.9], 0),
    ],
)
def test_best_weights_are_kept(tmp_path, scores, best_epoch):
    model, checkpoint = fit(scores, tmp_path)
    assert model.epoch == len(scores) - 1

    checkpoint.restore_best_weights(model)

    assert checkpoint.best_epoch == best_epoch
    assert model.epoch == best_epoch
    # There is a single checkpoint, where the training service expects it, with the same weights as the model
    checkpoints = list(tmp_path.rglob("*.ckpt"))
    assert checkpoints == [tmp_path / "weights" / "lightning" / "model.ckpt"]
    assert torch.load(checkpoints[0], weights_only=True)["state_dict"]["epoch"] == best_epoch


@pytest.mark.parametrize(
    "stopped_epoch, best_epoch, expected",
    [
        (0, None, None),
        (32, None, "Stopped early after 33 of 200 epochs."),
        (0, 12, "Kept the weights of epoch 13 (validation image_AUROC 0.933)."),
        (32, 12, "Stopped early after 33 of 200 epochs. Kept the weights of epoch 13 (validation image_AUROC 0.933)."),
    ],
)
def test_summarize(stopped_epoch, best_epoch, expected):
    callbacks = ValidationCallbacks(TrainingOptions(keep_best_weights=True), monitor="image_AUROC", patience=20)
    callbacks.early_stopping.stopped_epoch = stopped_epoch
    callbacks.best_checkpoint.best_epoch = best_epoch
    callbacks.best_checkpoint.best_model_score = torch.tensor(0.9333)

    assert callbacks.summarize(max_epochs=200) == expected


def test_nothing_to_restore_or_summarize_by_default():
    callbacks = ValidationCallbacks(TrainingOptions(early_stopping=False), monitor="image_AUROC", patience=20)

    callbacks.restore_best_weights(ScriptedModel([]))

    assert callbacks.callbacks == []
    assert callbacks.summarize(max_epochs=200) is None
