# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""A project's alignment of parts with their CAD: its settings and CAD, the guess taken from a reference image, and the
aligners that redraw images for training and inference.

A model keeps a copy of the settings and the CAD it was trained with (its folder's `alignment/`), so that inference
always aligns images as its training did, whatever the project's settings become.
"""

import asyncio
import base64
import os
import shutil
import threading
from functools import lru_cache
from pathlib import Path
from uuid import UUID

import cv2
import numpy as np
from loguru import logger

from pydantic_models.alignment import AlignmentGuess, AlignmentPreview, AlignmentSettings, AlignmentSettingsUpdate
from repositories.binary_repo import AlignmentBinaryRepository, ImageBinaryRepository, ModelBinaryRepository

SETTINGS_FILE = "settings.json"
CAD_FILE = "cad"  # + the uploaded file's extension
CAD_EXTENSIONS = (".stl", ".obj", ".ply", ".off", ".glb")
MODEL_FOLDER = "alignment"
_lock = threading.Lock()
_aligners: dict[tuple[str, int], object] = {}


class AlignmentError(ValueError):
    pass


def _cad_path(folder: str | Path) -> Path | None:
    return next((p for p in Path(folder).glob(f"{CAD_FILE}.*") if p.suffix.lower() in CAD_EXTENSIONS), None)


def read_settings(folder: str | Path) -> AlignmentSettings:
    """The alignment settings in a folder (a project's or a model's); the defaults if none were saved."""
    path = Path(folder) / SETTINGS_FILE
    return AlignmentSettings.model_validate_json(path.read_text()) if path.exists() else AlignmentSettings()


@lru_cache(maxsize=1)
def _region_finder():  # heavy: SAM2 is loaded once per process, when first needed
    from alignment.regions import RegionFinder  # noqa: PLC0415

    return RegionFinder()


@lru_cache(maxsize=8)
def _cad(path: str, mtime: float):  # noqa: ARG001  # mtime: a new upload is a new model
    from alignment.cad import CadModel  # noqa: PLC0415

    return CadModel(path)


def release_region_finder() -> None:
    """Free SAM2's memory, e.g. before training on the GPU; it is loaded again when next needed."""
    _aligners.clear()
    _region_finder.cache_clear()
    import torch  # noqa: PLC0415

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def aligner_for(folder: str | Path, height: int, guided: bool = True):  # noqa: ANN201
    """The aligner of the settings and CAD in a folder (a project's or a model's), for images of a given height."""
    from alignment.cad import Guess  # noqa: PLC0415
    from alignment.pipeline import Aligner  # noqa: PLC0415
    from alignment.redraw import StandardView  # noqa: PLC0415

    settings = read_settings(folder)
    cad_path = _cad_path(folder)
    if cad_path is None:
        raise AlignmentError("No CAD was uploaded")
    cad = _cad(str(cad_path), cad_path.stat().st_mtime)
    f = settings.focal_at(height)
    guess = None
    if guided:
        if settings.guess is None:
            raise AlignmentError("No reference image was chosen")
        g = settings.guess
        guess = Guess(
            np.array(g.rotation),
            upside_down=g.upside_down,
            tolerance=g.tolerance,
            distance=g.distance,
            distance_tolerance=g.distance_tolerance,
        )
    view_rotation = np.array(settings.guess.rotation) if settings.guess else np.eye(3)
    view = StandardView(cad, view_rotation, settings.guess.distance if settings.guess else 3 * cad.diameter)
    with _lock:
        finder = _region_finder()
    # no search of every orientation when a part does not match the guess: it is not inspected
    return Aligner(
        cad,
        f,
        view,
        finder,
        guess=guess,
        min_score=settings.min_score,
        z_range=(0.5 * cad.extent, 50 * cad.extent),
        fallback=False,
    )


def cached_aligner(folder: str, height: int):  # noqa: ANN201
    """aligner_for, kept per folder and image height: a model's settings and CAD do not change."""
    key = (folder, height)
    if key not in _aligners:
        _aligners[key] = aligner_for(folder, height)
    return _aligners[key]


def encode_png(rgb: np.ndarray) -> str:
    """An RGB image as base64 PNG."""
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise ValueError("Failed to encode image")
    return base64.b64encode(buf.tobytes()).decode()


def overlay(image: np.ndarray, aligner, fit) -> np.ndarray:  # noqa: ANN001
    """The image with the fitted CAD's outline and holes drawn on it."""
    h, w = image.shape[:2]
    m = aligner.cad.render(fit.R, fit.t, aligner.f, w, h)[0].astype(np.uint8)
    contours, _ = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    out = image.copy()
    colour = (0, 200, 0) if fit.score >= aligner.min_score else (230, 60, 0)
    cv2.drawContours(out, contours, -1, colour, max(1, h // 300))
    return out


class AlignmentService:
    @staticmethod
    def folder(project_id: UUID) -> str:
        return AlignmentBinaryRepository(project_id).project_folder_path

    @classmethod
    def get_settings(cls, project_id: UUID) -> AlignmentSettings:
        return read_settings(cls.folder(project_id))

    @classmethod
    async def _save(cls, project_id: UUID, settings: AlignmentSettings) -> AlignmentSettings:
        await AlignmentBinaryRepository(project_id).save_file(
            SETTINGS_FILE, settings.model_dump_json(indent=2).encode()
        )
        return settings

    @classmethod
    async def update_settings(cls, project_id: UUID, update: AlignmentSettingsUpdate) -> AlignmentSettings:
        settings = cls.get_settings(project_id)
        values = update.model_dump(exclude_none=True)
        guess_fields = {k: values.pop(k) for k in ("upside_down", "tolerance") if k in values}
        settings = settings.model_copy(update=values)
        if guess_fields and settings.guess is not None:
            settings.guess = settings.guess.model_copy(update=guess_fields)
        if "focal_length" in values or "focal_height" in values:
            settings.guess = None  # the distance found from the reference image depends on the focal length
            settings.reference_media_id = None
        return await cls._save(project_id, settings)

    @classmethod
    async def upload_cad(cls, project_id: UUID, content: bytes, filename: str) -> AlignmentSettings:
        """Store a CAD (a mesh in millimetres) for the project. The guess, found with the previous CAD, is cleared."""
        extension = Path(filename).suffix.lower()
        if extension not in CAD_EXTENSIONS:
            raise AlignmentError(f"Unsupported CAD format `{extension}`; use one of {', '.join(CAD_EXTENSIONS)}")
        extent = await asyncio.to_thread(cls._check_mesh, content, extension)
        repo = AlignmentBinaryRepository(project_id)
        old = _cad_path(repo.project_folder_path)
        if old is not None:
            await repo.delete_file(old.name)
        await repo.save_file(CAD_FILE + extension, content)
        logger.info(f"Stored CAD `{filename}` for project `{project_id}`, {extent:.1f} mm across")
        settings = cls.get_settings(project_id).model_copy(
            update={"cad_filename": filename, "guess": None, "reference_media_id": None}
        )
        return await cls._save(project_id, settings)

    @staticmethod
    def _check_mesh(content: bytes, extension: str) -> float:
        import trimesh  # noqa: PLC0415

        try:
            mesh = trimesh.load(trimesh.util.wrap_as_stream(content), file_type=extension[1:], force="mesh")
        except Exception as e:
            raise AlignmentError(f"The CAD could not be read: {e}") from e
        if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
            raise AlignmentError("The CAD has no surface")
        extent = float(np.max(mesh.extents))
        if not 1 <= extent <= 5000:
            raise AlignmentError(f"The CAD is {extent:g} units across: it should be in millimetres")
        return extent

    @classmethod
    async def set_reference(cls, project_id: UUID, media_id: UUID, filename: str) -> AlignmentPreview:
        """Find the part in a reference image without a guess, and keep its pose as the guess."""
        settings = cls.get_settings(project_id)
        if settings.focal_length is None:
            raise AlignmentError("Set the camera's focal length first")
        path = ImageBinaryRepository(project_id).get_full_path(filename)

        def _search() -> tuple[AlignmentPreview, AlignmentGuess | None]:
            image = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
            aligner = aligner_for(cls.folder(project_id), image.shape[0], guided=False)
            result = aligner.find(image)
            if result.fit is None:
                return AlignmentPreview(status=result.status.value), None
            guess = AlignmentGuess(rotation=result.fit.R.tolist(), distance=float(result.fit.t[2]))
            return (
                AlignmentPreview(
                    status=result.status.value,
                    score=result.fit.score,
                    overlay=encode_png(overlay(image, aligner, result.fit)),
                ),
                guess if result.fit.score >= aligner.min_score else None,
            )

        preview, guess = await asyncio.to_thread(_search)
        if guess is not None:
            if settings.guess is not None:  # keep the user's choices
                guess = guess.model_copy(
                    update={"upside_down": settings.guess.upside_down, "tolerance": settings.guess.tolerance}
                )
            await cls._save(project_id, settings.model_copy(update={"guess": guess, "reference_media_id": media_id}))
            aligned = await cls.preview(project_id, filename)
            preview.aligned = aligned.aligned
        return preview

    @classmethod
    async def preview(cls, project_id: UUID, filename: str) -> AlignmentPreview:
        """Align one image of the project's dataset with the project's current settings."""
        path = ImageBinaryRepository(project_id).get_full_path(filename)

        def _align() -> AlignmentPreview:
            image = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
            aligner = aligner_for(cls.folder(project_id), image.shape[0])
            result = aligner.find(image)
            return AlignmentPreview(
                status=result.status.value,
                score=result.fit.score if result.fit else None,
                overlay=encode_png(overlay(image, aligner, result.fit)) if result.fit else None,
                aligned=encode_png(result.image) if result.image is not None else None,
            )

        return await asyncio.to_thread(_align)

    @classmethod
    def copy_to_model(cls, project_id: UUID, model_id: UUID) -> bool:
        """Give a model the project's alignment, when it is ready. Returns whether the model aligns its images."""
        settings = cls.get_settings(project_id)
        if not settings.is_ready:
            return False
        source = Path(cls.folder(project_id))
        target = Path(ModelBinaryRepository(project_id, model_id).model_folder_path) / MODEL_FOLDER
        target.mkdir(parents=True, exist_ok=True)
        cad = _cad_path(source)
        assert cad is not None  # noqa: S101  # is_ready
        shutil.copy2(cad, target / cad.name)
        (target / SETTINGS_FILE).write_text(settings.model_dump_json(indent=2))
        return True

    @staticmethod
    def model_folder(project_id: UUID, model_id: UUID) -> str | None:
        """The model's alignment folder, if the model aligns its images."""
        folder = os.path.join(ModelBinaryRepository(project_id, model_id).model_folder_path, MODEL_FOLDER)
        return folder if os.path.exists(os.path.join(folder, SETTINGS_FILE)) else None

    @staticmethod
    def align_dataset_folder(folder: str, dataset_root: str) -> tuple[int, int]:
        """Replace every image under the dataset folder by its aligned view; images not aligned are removed.
        Returns (aligned, removed)."""
        aligned, removed = 0, 0
        aligners: dict[int, object] = {}
        for path in sorted(Path(dataset_root).rglob("*")):
            if not path.is_file() or path.suffix.lower() not in {
                ".png",
                ".jpg",
                ".jpeg",
                ".bmp",
                ".tif",
                ".tiff",
                ".webp",
            }:
                continue
            image = cv2.imread(str(path))
            if image is None:
                continue
            h = image.shape[0]
            if h not in aligners:
                aligners[h] = aligner_for(folder, h)
            result = aligners[h].find(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))  # type: ignore[attr-defined]
            path.unlink()
            if result.image is None:
                removed += 1
                logger.info(f"Not aligned, left out of training: {path.name} ({result.status.value})")
                continue
            cv2.imwrite(str(path.with_suffix(".png")), cv2.cvtColor(result.image, cv2.COLOR_RGB2BGR))
            aligned += 1
        release_region_finder()  # the model trained next needs the memory
        return aligned, removed
