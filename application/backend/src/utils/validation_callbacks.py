# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from anomalib.callbacks import ModelCheckpoint
from anomalib.utils.serialization import anomalib_safe_globals
from lightning.pytorch.callbacks import Callback, EarlyStopping

from pydantic_models.job import TrainingOptions

if TYPE_CHECKING:
    from anomalib.models import AnomalibModule
    from lightning.pytorch import LightningModule, Trainer


class BestModelCheckpoint(ModelCheckpoint):
    """Keep the checkpoint of the epoch with the best validation score, instead of the one of the last epoch.

    The checkpoint is saved where `Engine` saves it by default. Among epochs with the same score, which are common with
    few validation images, the last one is kept since it is the most trained.

    Args:
        monitor: Name of the validation score, the higher the better
    """

    def __init__(self, monitor: str) -> None:
        super().__init__(filename="model", monitor=monitor, mode="max", auto_insert_metric_name=False)
        self.best_epoch: int | None = None

    def setup(self, trainer: "Trainer", pl_module: "LightningModule", stage: str) -> None:
        self.dirpath = str(Path(trainer.default_root_dir) / "weights" / "lightning")
        super().setup(trainer, pl_module, stage)

    def check_monitor_top_k(self, trainer: "Trainer", current: torch.Tensor | None = None) -> bool:
        if super().check_monitor_top_k(trainer, current):
            return True
        return current is not None and self.best_model_score is not None and bool(current >= self.best_model_score)

    def _update_best_and_save(
        self, current: torch.Tensor, trainer: "Trainer", monitor_candidates: dict[str, torch.Tensor]
    ) -> None:
        super()._update_best_and_save(current, trainer, monitor_candidates)
        self.best_epoch = trainer.current_epoch

    def restore_best_weights(self, model: "AnomalibModule") -> None:
        """Load the weights of the best epoch, along with its threshold and normalization, into the trained model."""
        with anomalib_safe_globals(extra=type(model).checkpoint_safe_globals()):
            checkpoint = torch.load(self.best_model_path, map_location=model.device, weights_only=True)
        model.load_state_dict(checkpoint["state_dict"])


class ValidationCallbacks:
    """Callbacks that depend on the validation score, according to the options of a training.

    Args:
        options: Options of the training
        monitor: Name of the validation score, the higher the better
        patience: Number of epochs without improvement before stopping early
    """

    def __init__(self, options: TrainingOptions, monitor: str, patience: int) -> None:
        self.early_stopping = (
            EarlyStopping(monitor=monitor, mode="max", patience=patience) if options.early_stopping else None
        )
        self.best_checkpoint = BestModelCheckpoint(monitor=monitor) if options.keep_best_weights else None

    @property
    def callbacks(self) -> list[Callback]:
        return [callback for callback in (self.early_stopping, self.best_checkpoint) if callback is not None]

    def restore_best_weights(self, model: "AnomalibModule") -> None:
        """Load the best weights into the trained model, if they were kept."""
        if self.best_checkpoint is not None and self.best_checkpoint.best_model_path:
            self.best_checkpoint.restore_best_weights(model)

    def summarize(self, max_epochs: int) -> str | None:
        """Summarize how the training ended, None if after all the epochs with the weights of the last one."""
        summary = []
        if self.early_stopping is not None and self.early_stopping.stopped_epoch:
            summary.append(f"Stopped early after {self.early_stopping.stopped_epoch + 1} of {max_epochs} epochs.")
        if self.best_checkpoint is not None and self.best_checkpoint.best_epoch is not None:
            score = f"{self.best_checkpoint.monitor} {self.best_checkpoint.best_model_score:.3f}"
            summary.append(f"Kept the weights of epoch {self.best_checkpoint.best_epoch + 1} (validation {score}).")
        return " ".join(summary) or None
