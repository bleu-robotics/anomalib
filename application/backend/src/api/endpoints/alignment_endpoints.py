# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""A project's alignment of parts with their CAD."""

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Body, Depends, HTTPException, UploadFile, status

from api.dependencies import get_media_id, get_project_id
from api.endpoints import API_PREFIX
from pydantic_models.alignment import AlignmentPreview, AlignmentSettings, AlignmentSettingsUpdate
from services.alignment_service import AlignmentError, AlignmentService
from services.media_service import MediaService

router = APIRouter(prefix=API_PREFIX + "/projects/{project_id}", tags=["alignment"])

_ERRORS = {status.HTTP_400_BAD_REQUEST: {"description": "The alignment is not set up for this"}}


async def _media_filename(project_id: UUID, media_id: UUID) -> str:
    media = await MediaService.get_media_by_id(project_id=project_id, media_id=media_id)
    if media is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Media with ID {media_id} not found")
    return media.filename


@router.get("/alignment")
async def get_alignment(project_id: Annotated[UUID, Depends(get_project_id)]) -> AlignmentSettings:
    """The project's alignment settings."""
    return AlignmentService.get_settings(project_id)


@router.patch("/alignment", responses=_ERRORS)
async def update_alignment(
    project_id: Annotated[UUID, Depends(get_project_id)], update: Annotated[AlignmentSettingsUpdate, Body()]
) -> AlignmentSettings:
    """Change the project's alignment settings. Changing the focal length clears the guess."""
    return await AlignmentService.update_settings(project_id, update)


@router.put("/alignment/cad", responses=_ERRORS)
async def upload_cad(project_id: Annotated[UUID, Depends(get_project_id)], file: UploadFile) -> AlignmentSettings:
    """Upload the part's CAD: a mesh in millimetres (STL, OBJ, PLY, OFF or GLB). It clears the guess."""
    try:
        return await AlignmentService.upload_cad(project_id, await file.read(), file.filename or "cad.stl")
    except AlignmentError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)) from e


@router.post("/alignment:reference", responses=_ERRORS)
async def set_reference(
    project_id: Annotated[UUID, Depends(get_project_id)],
    media_id: Annotated[UUID, Body(embed=True, description="An image of the dataset showing a good part")],
) -> AlignmentPreview:
    """Find the part in a reference image by searching every orientation, and keep its pose as the guess: how
    parts are expected to appear. The guess is kept only if the CAD matches the image well enough."""
    filename = await _media_filename(project_id, media_id)
    try:
        return await AlignmentService.set_reference(project_id, media_id, filename)
    except AlignmentError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)) from e


@router.get("/images/{media_id}/alignment", responses=_ERRORS)
async def get_image_alignment(
    project_id: Annotated[UUID, Depends(get_project_id)], media_id: Annotated[UUID, Depends(get_media_id)]
) -> AlignmentPreview:
    """Align one image of the dataset with the project's settings: the fitted CAD and the part's aligned view."""
    filename = await _media_filename(project_id, media_id)
    try:
        return await AlignmentService.preview(project_id, filename)
    except AlignmentError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)) from e
