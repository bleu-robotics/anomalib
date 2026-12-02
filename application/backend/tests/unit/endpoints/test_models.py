# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest
from fastapi import status

from api.dependencies import get_model_service
from main import app
from pydantic_models import Model, ModelList
from pydantic_models.base import Pagination
from pydantic_models.pipeline import Pipeline, PipelineStatus
from services import ModelService, ResourceNotFoundError
from services.exceptions import ResourceType


@pytest.fixture
def fxt_model(fxt_project):
    id = uuid4()
    return Model(
        id=id,
        name=f"test_model ({str(id).split('-')[0]})",
        architecture="padim",
        project_id=fxt_project.id,
        export_path="/path/to/model",
        train_job_id=uuid4(),
        dataset_snapshot_id=uuid4(),
        size=1024,
    )


@pytest.fixture
def fxt_model_service() -> MagicMock:
    model_service = MagicMock(spec=ModelService)
    app.dependency_overrides[get_model_service] = lambda: model_service
    return model_service


@pytest.fixture(autouse=True)
def fxt_active_models():
    """Models loaded in the API process."""
    app.state.active_models = {}
    yield app.state.active_models
    del app.state.active_models


def test_get_models_empty(fxt_client, fxt_model_service, fxt_project):
    project_id = fxt_project.id
    fxt_model_service.get_model_list.return_value = ModelList(
        models=[],
        pagination=Pagination(offset=0, limit=20, count=0, total=0),
    )

    response = fxt_client.get(f"/api/projects/{project_id}/models")
    assert response.status_code == status.HTTP_200_OK
    assert response.json()["models"] == []
    fxt_model_service.get_model_list.assert_called_once_with(project_id=project_id, limit=20, offset=0)


def test_get_models(fxt_client, fxt_model_service, fxt_model, fxt_project):
    project_id = fxt_project.id
    fxt_model_service.get_model_list.return_value = ModelList(
        models=[fxt_model],
        pagination=Pagination(offset=0, limit=20, count=1, total=1),
    )

    response = fxt_client.get(f"/api/projects/{project_id}/models")
    assert response.status_code == status.HTTP_200_OK
    assert len(response.json()["models"]) == 1
    assert response.json()["models"][0]["size"] == 1024
    fxt_model_service.get_model_list.assert_called_once_with(project_id=project_id, limit=20, offset=0)


def test_delete_model_success(fxt_client, fxt_model_service, fxt_project):
    project_id = fxt_project.id
    model_id = uuid4()

    response = fxt_client.delete(f"/api/projects/{project_id}/models/{model_id}")

    assert response.status_code == status.HTTP_204_NO_CONTENT
    fxt_model_service.delete_model.assert_called_once_with(project_id=project_id, model_id=model_id)
    # Otherwise the deleted model would stay in memory, without any way to unload it
    fxt_model_service.unload_model.assert_called_once_with(model_id, app.state.active_models)


def make_pipeline(project_id, model_id, pipeline_status):
    return Pipeline.model_construct(
        project_id=project_id, model=MagicMock(id=model_id) if model_id else None, status=pipeline_status
    )


@pytest.mark.parametrize(
    "is_pipeline_model, pipeline_status, expected_status",
    [
        (True, PipelineStatus.RUNNING, status.HTTP_409_CONFLICT),
        (True, PipelineStatus.ACTIVE, status.HTTP_204_NO_CONTENT),
        (False, PipelineStatus.RUNNING, status.HTTP_204_NO_CONTENT),
        (False, None, status.HTTP_204_NO_CONTENT),  # no active pipeline
    ],
)
def test_unload_model(fxt_client, fxt_model_service, fxt_model, is_pipeline_model, pipeline_status, expected_status):
    """Any model can be unloaded, except the one used by the running pipeline."""
    fxt_model_service.get_model_by_id.return_value = fxt_model
    pipeline = None
    if pipeline_status is not None:
        pipeline = make_pipeline(fxt_model.project_id, fxt_model.id if is_pipeline_model else uuid4(), pipeline_status)

    with patch("api.endpoints.model_endpoints.PipelineService.get_active_pipeline", return_value=pipeline):
        response = fxt_client.post(f"/api/projects/{fxt_model.project_id}/models/{fxt_model.id}:unload")

    assert response.status_code == expected_status
    if expected_status == status.HTTP_204_NO_CONTENT:
        fxt_model_service.unload_model.assert_called_once_with(fxt_model.id, app.state.active_models)
    else:
        fxt_model_service.unload_model.assert_not_called()


def test_unload_model_not_found(fxt_client, fxt_model_service, fxt_project):
    fxt_model_service.get_model_by_id.return_value = None

    response = fxt_client.post(f"/api/projects/{fxt_project.id}/models/{uuid4()}:unload")

    assert response.status_code == status.HTTP_404_NOT_FOUND
    fxt_model_service.unload_model.assert_not_called()


def test_delete_model_not_found(fxt_client, fxt_model_service, fxt_project):
    project_id = fxt_project.id
    model_id = uuid4()
    fxt_model_service.delete_model.side_effect = ResourceNotFoundError(ResourceType.MODEL, str(model_id))

    response = fxt_client.delete(f"/api/projects/{project_id}/models/{model_id}")

    assert response.status_code == status.HTTP_404_NOT_FOUND
    assert "not found" in response.json()["detail"].lower()
