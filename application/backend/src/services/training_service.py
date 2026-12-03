# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
import asyncio
import os
import shutil
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

from anomalib.data import Folder
from anomalib.data.utils import TestSplitMode, ValSplitMode
from anomalib.deploy import ExportType
from anomalib.engine import Engine, XPUAccelerator
from anomalib.engine.strategy.xpu_single import SingleXPUStrategy
from anomalib.loggers import AnomalibTensorBoardLogger
from anomalib.metrics import AUROC, F1Score
from anomalib.metrics.evaluator import Evaluator
from anomalib.models import get_model
from anomalib.utils.path import resolve_versioned_path
from loguru import logger
from pydantic import ValidationError

from core.logging.utils import CaptureOutput
from pydantic_models import Job, JobStatus, JobType, Model
from pydantic_models.job import RotationAugmentation, TrainingOptions, TrainJobPayload
from repositories.binary_repo import ModelBinaryRepository
from services import ModelService
from services.alignment_service import AlignmentService
from services.dataset_snapshot_service import DatasetSnapshotService
from services.job_service import JobService
from services.system_service import SystemService
from settings import Settings, get_settings
from utils.callbacks import AnomalibStudioProgressCallback, ProgressSyncParams
from utils.model_variants import resolve_model_variant
from utils.rotation_folder import RotationFolder
from utils.validation_callbacks import ValidationCallbacks

settings: Settings = get_settings()

# One anomalous image is needed in the validation set and one in the test set.
MIN_ANOMALOUS_IMAGES = 2
# Image-level AUROC saturates much earlier than pixel-level AUROC on small datasets, so stopping
# with the patience used for pixel-level AUROC would leave iterative models undertrained.
PIXEL_AUROC_PATIENCE = 5
IMAGE_AUROC_PATIENCE = 20
# Fixed so that models trained on the same dataset are validated and tested on the same images.
SPLIT_SEED = 42


class TrainingService:
    """Service for managing model training jobs.

    Handles the complete training pipeline including job fetching, model training,
    status updates, and error handling. Currently, using asyncio.to_thread for
    CPU-intensive training to maintain event loop responsiveness.

    Note: asyncio.to_thread is used assuming single concurrent training job.
    For true parallelism with multiple training jobs, consider ProcessPoolExecutor.
    """

    @classmethod
    async def train_pending_job(cls) -> Model | None:
        """Process the next pending training job from the queue.

        Fetches a pending job, executes training in a separate thread to maintain
        event loop responsiveness, and updates job status accordingly.

        Returns:
            Model: Trained model if successful, None if no pending jobs
        """
        job_service = JobService()
        job = await job_service.get_pending_train_job()
        if job is None:
            logger.trace("No pending training job")
            return None

        # Run the training job with logging context
        from core.logging.utils import job_logging_ctx  # noqa: PLC0415

        with job_logging_ctx(job_id=str(job.id)):
            return await cls._run_training_job(job, job_service)

    @classmethod
    async def _run_training_job(cls, job: Job, job_service: JobService) -> Model | None:  # noqa: PLR0915, PLR0914
        # Mark job as running
        await job_service.update_job_status(job_id=job.id, status=JobStatus.RUNNING, message="Training started")
        project_id = job.project_id
        try:
            payload = TrainJobPayload.model_validate({**job.payload, "project_id": str(project_id)})
        except ValidationError as e:
            logger.error(f"Failed to validate training job payload: {e}")
            await job_service.update_job_status(
                job_id=job.id, status=JobStatus.FAILED, message=f"Failed to validate training job payload: {e}"
            )
            return None
        model_id = uuid4()
        model_name_suffix = f" ({str(model_id).split('-')[0]})"
        truncated_model_name = payload.model_name[: (255 - len(model_name_suffix))]
        model_name = f"{truncated_model_name}{model_name_suffix}"
        device_type = payload.device.type if payload.device else None
        device_index = payload.device.index if payload.device else None
        snapshot_id = UUID(payload.dataset_snapshot_id) if payload.dataset_snapshot_id else None
        max_epochs: int = payload.max_epochs if payload.max_epochs is not None else 200

        synchronization_task: asyncio.Task[None] | None = None
        synchronization_parameters = ProgressSyncParams()
        model: Model | None = None  # Initialize model to None

        try:
            model_service = ModelService()
            snapshot = await DatasetSnapshotService.get_or_create_snapshot(
                project_id=project_id,
                snapshot_id=snapshot_id,
            )
            snapshot_id = snapshot.id

            model = Model(
                id=model_id,
                project_id=project_id,
                name=model_name,
                architecture=payload.model_name,
                train_job_id=job.id,
                dataset_snapshot_id=snapshot_id,
            )
            logger.info(f"Training model `{model_name}` for job `{job.id}` using snapshot `{snapshot_id}`")

            synchronization_task = asyncio.create_task(
                cls._sync_progress_with_db(
                    job_service=job_service,
                    job_id=job.id,
                    synchronization_parameters=synchronization_parameters,
                ),
            )

            # Use the context manager from DatasetSnapshotService to prepare data
            async with DatasetSnapshotService.use_snapshot_as_folder(snapshot_id, project_id) as dataset_root:
                aligned = await cls._align_dataset(project_id, dataset_root, synchronization_parameters)
                # Use asyncio.to_thread to keep event loop responsive
                # TODO: Consider ProcessPoolExecutor for true parallelism with multiple jobs
                trained_model = await asyncio.to_thread(
                    cls._train_model,
                    model=model,
                    device_type=device_type,
                    device_index=device_index,
                    synchronization_parameters=synchronization_parameters,
                    max_epochs=max_epochs,
                    dataset_root=dataset_root,
                    options=payload,
                )

            if synchronization_parameters.cancel_training_event.is_set():
                await cls._handle_job_cancellation(job_service=job_service, job=job, model=model)
                return None

            if trained_model is None:
                raise ValueError("Training failed - model is None")
            if aligned:
                AlignmentService.copy_to_model(project_id, trained_model.id)

            return await model_service.create_model(trained_model)
        except Exception as e:
            logger.error(f"Failed to train pending training job: {e}")
            await job_service.update_job_status(
                job_id=job.id,
                status=JobStatus.FAILED,
                message=f"Failed with exception: {str(e)}",
            )
            if model and model.export_path:
                logger.warning(f"Deleting partially created model with id: {model.id}")
                await model_service.delete_model(project_id=project_id, model_id=model.id)
            raise e
        finally:
            logger.debug("Syncing progress with db stopped")
            if synchronization_task is not None and not synchronization_task.done():
                synchronization_task.cancel()
                try:
                    await synchronization_task
                except asyncio.CancelledError:
                    logger.info("Synchronization task cancelled successfully")
                except Exception as e:
                    logger.error(f"Synchronization task failed with: `{e}`")

            # bookkeeping after training completion
            # update must happen after synchronization task is cancelled to avoid overwriting
            job_ = await job_service.get_job_by_id(job_id=job.id)
            if job_ is not None and job_.is_running:
                logger.success(f"Successfully trained model: `{model_name}`")
                details = [f"Augmented with {payload.rotation}."] if payload.rotation else []
                details.extend(
                    filter(
                        None,
                        [
                            synchronization_parameters.alignment_summary,
                            synchronization_parameters.training_summary,
                            synchronization_parameters.test_summary,
                        ],
                    )
                )
                await job_service.update_job_status(
                    job_id=job.id,
                    status=JobStatus.COMPLETED,
                    message=" ".join(["Training completed successfully.", *details])
                    if details
                    else "Training completed successfully",
                )
            # Cleanup unused snapshot
            # If training succeeded, model is created and references snapshot, so it won't delete.
            # If training failed (model not created), it will delete if no other model uses it.
            if snapshot_id:
                await DatasetSnapshotService.delete_snapshot_if_unused(snapshot_id=snapshot_id, project_id=project_id)

    @staticmethod
    async def _align_dataset(
        project_id: UUID, dataset_root: str, synchronization_parameters: ProgressSyncParams
    ) -> bool:
        """Replace the dataset's images by their aligned views, if the project aligns its images."""
        if not AlignmentService.get_settings(project_id).is_ready:
            return False
        synchronization_parameters.message = "Aligning images with the CAD"
        kept, removed = await asyncio.to_thread(
            AlignmentService.align_dataset_folder, AlignmentService.folder(project_id), dataset_root
        )
        if kept == 0:
            raise ValueError("No image of the dataset could be aligned with the CAD")
        synchronization_parameters.alignment_summary = f"Aligned {kept} images with the CAD" + (
            f", {removed} not aligned were left out." if removed else "."
        )
        return True

    @staticmethod
    def _move_artifact(src_dir: Path, dest_dir: Path, file_name: str) -> None:
        src_path = src_dir / file_name
        if not src_path.exists():
            raise FileNotFoundError(f"Expected model file not found: {src_path}")
        if not dest_dir.exists():
            dest_dir.mkdir(exist_ok=True, parents=True)
        dest_path = dest_dir / file_name
        logger.info(f"Moving model file {src_path} to {dest_path}")
        shutil.move(str(src_path), str(dest_path))

    @staticmethod
    @CaptureOutput()
    def _train_model(  # noqa: PLR0915, PLR0912, PLR0914
        model: Model,
        synchronization_parameters: ProgressSyncParams,
        dataset_root: str,
        max_epochs: int,
        device_type: str | None = None,
        device_index: int | None = None,
        options: TrainingOptions = TrainingOptions(),
    ) -> Model | None:
        """Execute CPU-intensive model training using anomalib.

        This synchronous function runs in a separate thread via asyncio.to_thread
        to prevent blocking the event loop. Sets up the anomalib model, trains it
        on the dataset, and exports it in OpenVINO format.

        Args:
            model: Model object with training configuration
            synchronization_parameters: Parameters for synchronization between the main process and the training process
            dataset_root: Path to the temporary folder containing the extracted dataset
            device_type: Device type, e.g. 'cpu', 'xpu', 'cuda'
            device_index: Device index, e.g. 0, 1 (None for CPU/MPS/NPU)
            options: Options of the training

        Returns:
            Model: Trained model with updated export_path and is_ready=True
        """
        from core.logging import global_log_config  # noqa: PLC0415

        device_type = device_type.lower() if device_type else None  # anomalib expects lowercase device strings
        if device_type and not SystemService.is_device_supported_for_training(device_type):
            raise ValueError(
                f"Device type '{device_type}' is not supported for training. "
                f"Supported devices: {', '.join([d.type for d in SystemService.get_training_devices()])}",
            )

        training_device = device_type or "auto"
        logger.info(f"Training on device: {training_device}, device_index: {device_index}")

        model_binary_repo = ModelBinaryRepository(project_id=model.project_id, model_id=model.id)
        model.export_path = model_binary_repo.model_folder_path
        name = f"{model.project_id}-{model.architecture}"

        logger.info(f"Training from temp folder: {dataset_root}")
        use_real_anomalies = TrainingService._has_enough_anomalous_images(dataset_root)
        datamodule = TrainingService._create_datamodule(name, dataset_root, use_real_anomalies, options.rotation)

        # Initialize anomalib model and engine
        anomalib_model_name, model_args = resolve_model_variant(model.architecture)
        anomalib_model = get_model(
            model=anomalib_model_name,
            evaluator=TrainingService._create_evaluator(use_real_anomalies),
            **model_args,
        )

        tensorboard = AnomalibTensorBoardLogger(save_dir=global_log_config.tensorboard_log_path, name=name)
        kwargs: dict[str, Any] = {}
        if training_device == "xpu":
            kwargs["strategy"] = SingleXPUStrategy()
            kwargs["accelerator"] = XPUAccelerator()
        else:
            kwargs["accelerator"] = training_device

        work_dir = settings.data_dir / f"train-workspace-{model.id}"

        # Pixel-level scores need masks, which only synthetic anomalies have
        validation_callbacks = ValidationCallbacks(
            options,
            monitor="image_AUROC" if use_real_anomalies else "pixel_AUROC",
            patience=IMAGE_AUROC_PATIENCE if use_real_anomalies else PIXEL_AUROC_PATIENCE,
        )

        try:
            engine = Engine(
                default_root_dir=work_dir,
                logger=[tensorboard],
                devices=[device_index] if device_index is not None else 1,  # Single GPU training for now
                max_epochs=max_epochs,
                callbacks=[
                    AnomalibStudioProgressCallback(synchronization_parameters),
                    *validation_callbacks.callbacks,
                ],
                **kwargs,
            )

            # Execute training and export
            export_format = ExportType.OPENVINO
            engine.fit(model=anomalib_model, datamodule=datamodule)
            validation_callbacks.restore_best_weights(anomalib_model)
            synchronization_parameters.training_summary = validation_callbacks.summarize(max_epochs)

            # Find and set threshold metric
            for callback in engine.trainer.callbacks:  # type: ignore[attr-defined]
                if threshold := getattr(callback, "normalized_pixel_threshold", None):
                    logger.debug(f"Found pixel threshold set to: {threshold}")
                    model.threshold = threshold.item()
                    break

            if isinstance(getattr(anomalib_model.model, "backbone", None), str):
                model.backbone = anomalib_model.model.backbone  # type: ignore[assignment] # backbone is str here

            if synchronization_parameters.cancel_training_event.is_set():
                return None

            if use_real_anomalies:
                synchronization_parameters.test_summary = TrainingService._test_model(
                    engine, anomalib_model, datamodule
                )

            synchronization_parameters.message = "exporting model"

            engine.export(
                model=anomalib_model,
                export_type=export_format,
            )

            if model.export_path is None:
                raise ValueError("export_path must be set before exporting artifacts")
            if not Path(model.export_path).exists():
                Path(model.export_path).mkdir(exist_ok=True, parents=True)
            weights_path = resolve_versioned_path(work_dir / anomalib_model.name / name / "latest" / "weights")

            for file_name in ["model.xml", "model.bin"]:
                TrainingService._move_artifact(
                    src_dir=weights_path / "openvino", dest_dir=Path(model.export_path), file_name=file_name
                )
            TrainingService._move_artifact(
                src_dir=weights_path / "lightning",
                dest_dir=Path(model.export_path) / "checkpoint",
                file_name="model.ckpt",
            )

            model.is_ready = True
            model.size = TrainingService._compute_export_size(model.export_path)
            return model
        finally:
            if work_dir.exists():
                try:
                    shutil.rmtree(work_dir)
                except OSError as exc:
                    logger.warning(f"Failed to delete training workspace {work_dir}: {exc}")

    @staticmethod
    def _has_enough_anomalous_images(dataset_root: str) -> bool:
        """Check whether the dataset has enough anomalous images to validate and test on."""
        abnormal_dir = Path(dataset_root) / "abnormal"
        count = sum(1 for path in abnormal_dir.iterdir() if path.is_file()) if abnormal_dir.is_dir() else 0
        if 0 < count < MIN_ANOMALOUS_IMAGES:
            logger.warning(
                f"Ignoring {count} anomalous image(s): at least {MIN_ANOMALOUS_IMAGES} are needed. "
                "Falling back to synthetic anomalies."
            )
        return count >= MIN_ANOMALOUS_IMAGES

    @staticmethod
    def _create_datamodule(
        name: str, dataset_root: str, use_real_anomalies: bool, rotation: RotationAugmentation | None = None
    ) -> Folder:
        """Create the datamodule, with real anomalous images when available and synthetic ones otherwise.

        Anomalous images are never part of the training set: they are only used for validation
        (threshold, score normalization and early stopping) and testing.
        """
        # TODO: implement Parquet datamodule in anomalib to avoid folder extraction step
        kwargs: dict[str, Any] = {"val_split_mode": ValSplitMode.SYNTHETIC}
        if use_real_anomalies:
            # Once the studio supports defect masks, pass them here as `mask_dir` and enable
            # the pixel-level metrics in `_create_evaluator`.
            kwargs = {
                "abnormal_dir": os.path.join(dataset_root, "abnormal"),
                "test_split_mode": TestSplitMode.FROM_DIR,
                "val_split_mode": ValSplitMode.FROM_TEST,
                "seed": SPLIT_SEED,
            }
        kwargs |= {
            "name": name,
            "normal_dir": os.path.join(dataset_root, "normal"),
            "train_batch_size": 4,
            "eval_batch_size": 4,
        }
        if rotation is None:
            return Folder(**kwargs)
        logger.info(f"Using {rotation}")
        return RotationFolder(rotation=rotation, rotated_dir=os.path.join(dataset_root, "rotated"), **kwargs)

    @staticmethod
    def _create_evaluator(use_real_anomalies: bool) -> Evaluator:
        """Create the evaluator. Real anomalous images only have image-level labels, synthetic ones have masks."""
        image_metrics = [
            AUROC(fields=["pred_score", "gt_label"], prefix="image_"),
            F1Score(fields=["pred_label", "gt_label"], prefix="image_"),
        ]
        if use_real_anomalies:
            return Evaluator(
                val_metrics=[AUROC(fields=["pred_score", "gt_label"], prefix="image_")],
                test_metrics=image_metrics,
            )
        return Evaluator(
            val_metrics=[AUROC(fields=["anomaly_map", "gt_mask"], prefix="pixel_", strict=False)],
            test_metrics=[
                *image_metrics,
                AUROC(fields=["anomaly_map", "gt_mask"], prefix="pixel_", strict=False),
                F1Score(fields=["pred_mask", "gt_mask"], prefix="pixel_", strict=False),
            ],
        )

    @staticmethod
    def _test_model(engine: Engine, anomalib_model: Any, datamodule: Folder) -> str:
        """Test the trained model on held-out images and return a summary of the scores.

        A failing test must not discard the trained model, so errors end up in the summary.
        """
        try:
            results = engine.test(model=anomalib_model, datamodule=datamodule)
            scores = results[0] if results else {}
            labels = datamodule.test_data.samples.label_index
            summary = (
                f"Test on {int((labels == 0).sum())} normal and {int((labels == 1).sum())} anomalous images: "
                f"image AUROC {scores['image_AUROC']:.3f}, image F1 {scores['image_F1Score']:.3f}."
            )
        except Exception as e:
            logger.exception("Testing the trained model failed")
            summary = f"Testing the model failed: {e}"
        logger.info(summary)
        return summary

    @staticmethod
    async def _handle_job_cancellation(job_service: JobService, job: Job, model: Model) -> None:
        """Mark job as cancelled and remove partially exported artifacts."""
        logger.info("Training job `%s` cancelled by user", job.id)
        await job_service.update_job_status(
            job_id=job.id,
            status=JobStatus.CANCELED,
            message="Training cancelled by user",
        )

        model_binary_repo = ModelBinaryRepository(project_id=job.project_id, model_id=model.id)
        await model_binary_repo.delete_model_folder()

    @staticmethod
    def _compute_export_size(path: str | None) -> int | None:
        if path is None:
            return None

        try:
            path_obj = Path(path)
            if path_obj.is_file():
                return path_obj.stat().st_size
            if not path_obj.is_dir():
                logger.warning(f"Cannot compute export size because `{path}` is not a directory")
                return None
        except OSError as error:
            logger.error(f"Failed to access export path `{path}` while computing size: {error}")
            return None

        def iter_file_sizes():
            for root, _, files in os.walk(path, followlinks=False):
                for file_name in files:
                    file_path = os.path.join(root, file_name)
                    if Path(file_path).is_symlink():
                        continue
                    try:
                        yield Path(file_path).stat().st_size
                    except OSError:
                        continue

        return sum(iter_file_sizes())

    @classmethod
    async def _sync_progress_with_db(
        cls,
        job_service: JobService,
        job_id: UUID,
        synchronization_parameters: ProgressSyncParams,
    ) -> None:
        try:
            last_progress = 0
            last_message = ""
            while True:
                progress: int = synchronization_parameters.progress
                message = synchronization_parameters.message
                job = await job_service.get_job_by_id(job_id=job_id)
                if job is None:
                    logger.error(f"Job with id {job_id} not found, stopping progress sync")
                    break
                if job.status == JobStatus.CANCELED:
                    logger.info(f"Job with id {job_id} marked as cancelled, stopping training")
                    synchronization_parameters.cancel_training_event.set()
                    break
                if job.status != JobStatus.RUNNING:
                    logger.info(f"Job status changed to {job.status}, stopping progress sync")
                    break

                if progress != last_progress or message != last_message:
                    logger.trace(f"Syncing progress with db: {progress}% - {message}")
                    await job_service.update_job_progress(
                        job_id=job_id,
                        progress=progress,
                        message=message,
                    )
                await asyncio.sleep(0.5)
        except Exception as e:
            logger.exception("Failed to sync progress with db: %s", e)
            await job_service.update_job_status(job_id=job_id, status=JobStatus.FAILED, message="Training failed")
            raise

    @staticmethod
    async def abort_orphan_jobs() -> None:
        """Abort all running orphan training jobs (that do not belong to any worker).

        This method can be called during application shutdown/setup to ensure that
        any orphan in-progress training jobs are marked as failed.
        """
        query = {"status": JobStatus.RUNNING, "type": JobType.TRAINING}
        running_jobs = JobService.get_job_list_streaming(extra_filters=query)
        async for job in running_jobs:
            logger.warning(f"Aborting orphan training job with id: {job.id}")
            await JobService.update_job_status(
                job_id=job.id,
                status=JobStatus.FAILED,
                message="Job aborted due to application shutdown",
            )
