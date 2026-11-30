# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from anomalib.data import Folder
from anomalib.data.utils import ValSplitMode

from pydantic_models.job import RotationAugmentation

ROTATION_SEED = 42


def rotate_image(image: np.ndarray, angle: float) -> np.ndarray:
    """Rotate an image around its center, keeping its size.

    The corners left empty are filled by reflection: models would learn a constant color as normal.
    """
    height, width = image.shape[:2]
    matrix = cv2.getRotationMatrix2D(((width - 1) / 2, (height - 1) / 2), angle, 1.0)
    return cv2.warpAffine(image, matrix, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


class RotationFolder(Folder):
    """Folder datamodule with rotated copies of images.

    - Training set: copies are saved instead of rotating images on the fly, as some models see every image only once.
    - Validation set: one copy of every image, upside down if parts can be, so that the threshold also suits rotated
      parts. Not done with synthetic anomalies, which have masks.
    - Test set: unchanged, so that the scores are those of images as they were captured.

    Copies are made after the dataset is split, so that all the copies of an image are in the same set as the image.

    Args:
        rotation: Angles and number of copies
        rotated_dir: Directory to write the copies to
        **kwargs: Arguments of `Folder`
    """

    def __init__(self, *, rotation: RotationAugmentation, rotated_dir: str | Path, **kwargs) -> None:
        super().__init__(**kwargs)
        self.rotation = rotation
        self.rotated_dir = Path(rotated_dir)

    def _create_val_split(self) -> None:
        super()._create_val_split()
        rng = np.random.default_rng(ROTATION_SEED)
        is_upside_down = [self.rotation.upside_down and index % 2 == 1 for index in range(self.rotation.copies)]
        self.train_data.samples = self._add_copies(self.train_data.samples, "train", is_upside_down, rng)
        if self.val_split_mode != ValSplitMode.SYNTHETIC:
            self.val_data.samples = self._add_copies(self.val_data.samples, "val", [self.rotation.upside_down], rng)

    def _add_copies(
        self, samples: pd.DataFrame, subset: str, is_upside_down: list[bool], rng: np.random.Generator
    ) -> pd.DataFrame:
        """Add a rotated copy of every image for every item of `is_upside_down`."""
        directory = self.rotated_dir / subset
        directory.mkdir(parents=True, exist_ok=True)

        copies = []
        for _, sample in samples.iterrows():
            image_path = Path(sample.image_path)
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Failed to read image {image_path}")
            for index, upside_down in enumerate(is_upside_down):
                angle = rng.uniform(-self.rotation.max_angle, self.rotation.max_angle) + (180 if upside_down else 0)
                copy_path = directory / f"{image_path.stem}_{index}.png"
                cv2.imwrite(str(copy_path), rotate_image(image, angle))
                copy = sample.copy()
                copy["image_path"] = str(copy_path)
                copies.append(copy)

        augmented = pd.concat([samples, pd.DataFrame(copies)], ignore_index=True).astype(samples.dtypes.to_dict())
        augmented.attrs = samples.attrs
        return augmented
