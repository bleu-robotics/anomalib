# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from uuid import uuid4

import cv2
import numpy as np
import pytest
import trimesh

import services.alignment_service as alignment_service
from pydantic_models.alignment import AlignmentGuess, AlignmentSettingsUpdate
from pydantic_models.model import PredictionLabel
from repositories import binary_repo
from services.alignment_service import AlignmentError, AlignmentService
from services.model_service import ModelService


@pytest.fixture(autouse=True)
def fxt_data_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(binary_repo.settings, "data_dir", tmp_path)
    alignment_service._aligners.clear()
    return tmp_path


def _stl(extents=(60.0, 40.0, 10.0)) -> bytes:
    return trimesh.creation.box(extents=extents).export(file_type="stl")


def _ready(project_id):
    asyncio.run(AlignmentService.upload_cad(project_id, _stl(), "part.stl"))
    settings = AlignmentService.get_settings(project_id).model_copy(
        update={
            "enabled": True,
            "focal_length": 616.0,
            "guess": AlignmentGuess(rotation=np.eye(3).tolist(), distance=170.0),
        }
    )
    asyncio.run(AlignmentService._save(project_id, settings))


def test_settings_are_saved_and_a_new_focal_length_clears_the_guess():
    project_id = uuid4()
    assert AlignmentService.get_settings(project_id).enabled is False  # defaults before anything is saved
    _ready(project_id)
    assert AlignmentService.get_settings(project_id).is_ready

    asyncio.run(AlignmentService.update_settings(project_id, AlignmentSettingsUpdate(tolerance=20.0)))
    assert AlignmentService.get_settings(project_id).guess.tolerance == 20.0

    settings = asyncio.run(AlignmentService.update_settings(project_id, AlignmentSettingsUpdate(focal_length=700.0)))
    assert settings.guess is None
    assert not settings.is_ready


def test_focal_length_scales_with_the_image_height():
    project_id = uuid4()
    _ready(project_id)
    assert AlignmentService.get_settings(project_id).focal_at(1080) == pytest.approx(1386.0)


@pytest.mark.parametrize(
    ("content", "filename", "message"),
    [
        (_stl(), "part.step", "Unsupported CAD format"),
        (b"not a mesh", "part.stl", "could not be read|has no surface"),
        (_stl((0.06, 0.04, 0.01)), "part.stl", "should be in millimetres"),  # metres
    ],
)
def test_a_cad_that_is_not_a_mesh_in_millimetres_is_refused(content, filename, message):
    with pytest.raises(AlignmentError, match=message):
        asyncio.run(AlignmentService.upload_cad(uuid4(), content, filename))


def test_a_new_cad_replaces_the_old_one_and_clears_the_guess(fxt_data_dir):
    project_id = uuid4()
    _ready(project_id)
    settings = asyncio.run(
        AlignmentService.upload_cad(project_id, trimesh.creation.box().export(file_type="ply"), "b.ply")
    )
    folder = Path(AlignmentService.folder(project_id))
    assert sorted(p.name for p in folder.glob("cad.*")) == ["cad.ply"]
    assert settings.cad_filename == "b.ply"
    assert settings.guess is None


def test_a_model_keeps_the_alignment_it_was_trained_with():
    project_id, model_id = uuid4(), uuid4()
    assert AlignmentService.copy_to_model(project_id, model_id) is False  # not set up
    assert AlignmentService.model_folder(project_id, model_id) is None

    _ready(project_id)
    assert AlignmentService.copy_to_model(project_id, model_id) is True
    asyncio.run(AlignmentService.update_settings(project_id, AlignmentSettingsUpdate(focal_length=900.0)))

    folder = AlignmentService.model_folder(project_id, model_id)
    assert alignment_service.read_settings(folder).focal_length == 616.0
    assert alignment_service._cad_path(folder).name == "cad.stl"


def test_align_dataset_folder_replaces_images_and_leaves_out_those_not_aligned(tmp_path):
    root = tmp_path / "dataset"
    (root / "normal").mkdir(parents=True)
    for name in ("good.jpg", "bad.jpg"):
        cv2.imwrite(str(root / "normal" / name), np.full((48, 64, 3), 100, np.uint8))
    aligned_view = np.full((8, 8, 3), 7, np.uint8)
    aligner = MagicMock()
    aligner.find.side_effect = lambda image: SimpleNamespace(  # in sorted order: bad, then good
        image=None if aligner.find.call_count == 1 else aligned_view, status=SimpleNamespace(value="not_inspected")
    )

    with patch.object(alignment_service, "aligner_for", return_value=aligner):
        kept, removed = AlignmentService.align_dataset_folder("unused", str(root))

    assert (kept, removed) == (1, 1)
    assert sorted(p.name for p in (root / "normal").iterdir()) == ["good.png"]
    assert (cv2.imread(str(root / "normal" / "good.png")) == 7).all()


def _encoded(h=48, w=64) -> bytes:
    return cv2.imencode(".png", np.full((h, w, 3), 100, np.uint8))[1].tobytes()


def test_a_part_that_is_not_aligned_is_not_inspected():
    aligner = MagicMock()
    aligner.find.return_value = SimpleNamespace(image=None)
    model = MagicMock()

    with patch.object(alignment_service, "aligner_for", return_value=aligner):
        out = ModelService._run_prediction_pipeline(model, _encoded(), "padim", alignment_folder="folder")

    assert out["label"] == PredictionLabel.NOT_INSPECTED
    model.predict.assert_not_called()


def test_the_model_sees_the_aligned_view_and_its_map_comes_back_onto_the_image():
    view = np.full((256, 256, 3), 5, np.uint8)  # the model's input size, so it is passed on as is
    aligner = MagicMock(f=616.0)
    aligner.find.return_value = SimpleNamespace(image=view, valid=np.ones((256, 256), bool), fit="pose")
    aligner.view.to_photo.side_effect = lambda arr, fit, f, w, h: np.full((h, w), 0.5, np.float32)
    model = MagicMock()
    model.predict.return_value = SimpleNamespace(
        anomaly_map=np.full((1, 16, 16), 0.5, np.float32), pred_label=np.array(True), pred_score=np.array(0.9)
    )

    with patch.object(alignment_service, "aligner_for", return_value=aligner):
        out = ModelService._run_prediction_pipeline(model, _encoded(48, 64), "padim", alignment_folder="folder")

    assert model.predict.call_args.args[0] is view
    assert aligner.view.to_photo.call_args.args[3:] == (64, 48)
    assert out["label"] == PredictionLabel.ANOMALOUS
