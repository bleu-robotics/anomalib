# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
from uuid import UUID

from pydantic import BaseModel, Field


class AlignmentGuess(BaseModel):
    """How parts are expected to appear to the camera: the pose of the part in a reference image."""

    rotation: list[list[float]] = Field(description="Rotation of the CAD in the camera, 3 x 3")
    distance: float = Field(gt=0, description="Distance from the camera to the part's centre, in mm")
    upside_down: bool = Field(default=True, description="Parts may also arrive turned 180 degrees")
    tolerance: float = Field(default=30.0, gt=0, le=90, description="Largest turn from the guess, in degrees")
    distance_tolerance: float = Field(default=0.15, gt=0, lt=1, description="Largest change of distance, a share")


class AlignmentSettings(BaseModel):
    """Alignment of parts with their CAD: each image is redrawn from a standard camera before the model sees it."""

    enabled: bool = Field(default=False, description="Align images of new models; models keep their own settings")
    focal_length: float | None = Field(
        default=None, gt=0, description="The camera's focal length in pixels, at `focal_height` lines"
    )
    focal_height: int = Field(default=480, gt=0, description="Image height the focal length is given for")
    min_score: float = Field(default=0.65, gt=0, lt=1, description="Least edge score for an image to be inspected")
    cad_filename: str | None = Field(default=None, description="Name of the uploaded CAD file")
    reference_media_id: UUID | None = Field(default=None, description="The image the guess was taken from")
    guess: AlignmentGuess | None = None

    def focal_at(self, height: int) -> float:
        """The focal length for images of the given height."""
        if self.focal_length is None:
            raise ValueError("The camera's focal length is not set")
        return self.focal_length * height / self.focal_height

    @property
    def is_ready(self) -> bool:
        return self.enabled and self.cad_filename is not None and self.focal_length is not None and bool(self.guess)


class AlignmentSettingsUpdate(BaseModel):
    enabled: bool | None = None
    focal_length: float | None = Field(default=None, gt=0)
    focal_height: int | None = Field(default=None, gt=0)
    min_score: float | None = Field(default=None, gt=0, lt=1)
    upside_down: bool | None = None
    tolerance: float | None = Field(default=None, gt=0, le=90)


class AlignmentPreview(BaseModel):
    """The result of aligning one image."""

    status: str = Field(description="aligned, not_inspected or no_part")
    score: float | None = Field(default=None, description="Edge score of the fitted CAD, 0 to 1")
    overlay: str | None = Field(default=None, description="Base64 PNG: the image with the fitted CAD's edges")
    aligned: str | None = Field(default=None, description="Base64 PNG: the part redrawn from the standard camera")
