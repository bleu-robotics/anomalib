# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
import asyncio
import os
from typing import Annotated
from uuid import UUID

import anyio
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, UploadFile, status
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

from api.dependencies import PaginationLimit, get_media_id, get_media_service, get_project_id
from api.endpoints import API_PREFIX
from api.media_rest_validator import MediaRestValidator
from pydantic_models import Media, MediaList
from services.media_service import MediaService

media_api_prefix_url = API_PREFIX + "/projects/{project_id}"
media_router = APIRouter(
    prefix=media_api_prefix_url,
    tags=["media"],
)


@media_router.get(
    "/images",
    responses={
        status.HTTP_200_OK: {"description": "List of media items retrieved successfully"},
        status.HTTP_404_NOT_FOUND: {"description": "Project not found"},
    },
)
async def get_media_list(
    media_service: Annotated[MediaService, Depends(get_media_service)],
    project_id: Annotated[UUID, Depends(get_project_id)],
    limit: Annotated[int, Depends(PaginationLimit())],
    offset: Annotated[int, Query(ge=0)] = 0,
    is_anomalous: Annotated[
        bool | None, Query(description="Only return anomalous (true) or normal (false) images. Returns all if omitted.")
    ] = None,
) -> MediaList:
    """Endpoint to get list of all media"""
    return await media_service.get_media_list(
        project_id=project_id, limit=limit, offset=offset, is_anomalous=is_anomalous
    )


@media_router.get(
    "/images:export",
    responses={
        status.HTTP_200_OK: {
            "description": "Zip file of the images, in `normal/` and `anomalous/` folders",
            "content": {"application/zip": {}},
        },
    },
)
async def export_dataset(
    media_service: Annotated[MediaService, Depends(get_media_service)],
    project_id: Annotated[UUID, Depends(get_project_id)],
) -> FileResponse:
    """Download all images of the project, normal and anomalous, as a zip file."""
    zip_path = await media_service.export_dataset(project_id=project_id)
    return FileResponse(
        path=zip_path,
        filename="dataset.zip",
        media_type="application/zip",
        background=BackgroundTask(os.remove, zip_path),
    )


@media_router.get(
    "/images/{media_id}/full",
    response_model_exclude_none=True,
    responses={
        status.HTTP_200_OK: {"description": "Media file retrieved successfully"},
        status.HTTP_404_NOT_FOUND: {"description": "Media not found"},
    },
)
async def get_media(
    media_service: Annotated[MediaService, Depends(get_media_service)],
    project_id: Annotated[UUID, Depends(get_project_id)],
    media_id: Annotated[UUID, Depends(get_media_id)],
) -> FileResponse:
    """Endpoint to get media metadata by ID"""
    try:
        return FileResponse(await media_service.get_media_file_path(project_id=project_id, media_id=media_id))
    except FileNotFoundError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Media with ID {media_id} not found",
        ) from e


@media_router.get(
    "/images/{media_id}/thumbnail",
    response_model_exclude_none=True,
    responses={
        status.HTTP_200_OK: {"description": "Thumbnail retrieved successfully"},
        status.HTTP_404_NOT_FOUND: {"description": "Media not found"},
    },
)
async def get_media_thumbnail(
    media_service: Annotated[MediaService, Depends(get_media_service)],
    project_id: Annotated[UUID, Depends(get_project_id)],
    media_id: Annotated[UUID, Depends(get_media_id)],
) -> FileResponse:
    """Return a PNG thumbnail for the requested image."""
    try:
        thumbnail_path = await media_service.get_thumbnail_file_path(project_id=project_id, media_id=media_id)
        # Wait for thumbnail with timeout
        max_retries = 10  # 0.5 seconds
        for _ in range(max_retries):
            if await anyio.Path(thumbnail_path).exists():
                return FileResponse(thumbnail_path)
            await asyncio.sleep(0.05)
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Thumbnail for media with ID {media_id} not found",
        )
    except FileNotFoundError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Media with ID {media_id} not found",
        ) from e


@media_router.delete(
    "/images/{media_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    responses={
        status.HTTP_204_NO_CONTENT: {
            "description": "Image successfully deleted",
        },
        status.HTTP_400_BAD_REQUEST: {"description": "Invalid image ID"},
        status.HTTP_404_NOT_FOUND: {"description": "Image not found"},
    },
)
async def delete_media(
    media_service: Annotated[MediaService, Depends(get_media_service)],
    project_id: Annotated[UUID, Depends(get_project_id)],
    media_id: Annotated[UUID, Depends(get_media_id)],
) -> None:
    """Remove an image"""
    await media_service.delete_media(media_id=media_id, project_id=project_id)


@media_router.post(
    "/images",
    response_model_exclude_none=True,
    status_code=status.HTTP_201_CREATED,
    responses={
        status.HTTP_201_CREATED: {"description": "Image captured successfully"},
        status.HTTP_400_BAD_REQUEST: {"description": "Invalid image file"},
    },
)
async def capture_image(
    media_service: Annotated[MediaService, Depends(get_media_service)],
    project_id: Annotated[UUID, Depends(get_project_id)],
    file: Annotated[UploadFile, Depends(MediaRestValidator.validate_image_file)],
    background_tasks: BackgroundTasks,
    is_anomalous: Annotated[bool, Query(description="Whether the image shows an anomalous part")] = False,
) -> Media:
    """Endpoint to capture an image"""
    image_bytes = await file.read()
    if not file.filename or "." not in file.filename:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file must have an extension.")
    extension = "." + file.filename.rsplit(".", maxsplit=1)[-1]
    media = await media_service.upload_image(
        project_id=project_id,
        image=image_bytes,
        is_anomalous=is_anomalous,
        extension=extension,
        size=file.size,
    )

    background_tasks.add_task(
        media_service.generate_thumbnail,
        project_id=project_id,
        media_id=media.id,
        image=image_bytes,
    )
    return media
