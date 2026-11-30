# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
import asyncio
import queue
from io import BytesIO
from unittest.mock import MagicMock, patch
from uuid import uuid4

import numpy as np
import pytest
from PIL import Image

from workers.inference import InferenceWorker


@pytest.fixture
def fxt_unload_queue():
    return queue.Queue()


@pytest.fixture
def fxt_worker(fxt_unload_queue):
    return InferenceWorker(
        frame_queue=MagicMock(),
        pred_queue=MagicMock(),
        stop_event=MagicMock(),
        model_reload_event=MagicMock(),
        model_unload_queue=fxt_unload_queue,
        shm_name="shm",
        shm_lock=MagicMock(),
    )


@pytest.fixture
def mock_release_cuda_memory():
    with patch("workers.inference.release_cuda_memory") as mock_release:
        yield mock_release


class TestInferenceWorkerUnload:
    def test_unload_requested_models_only(self, fxt_worker, fxt_unload_queue, mock_release_cuda_memory):
        first_id, second_id, kept_id = uuid4(), uuid4(), uuid4()
        fxt_worker._cached_models = {model_id: MagicMock() for model_id in (first_id, second_id, kept_id)}
        fxt_unload_queue.put(first_id)
        fxt_unload_queue.put(second_id)

        fxt_worker._handle_model_unload()

        assert list(fxt_worker._cached_models) == [kept_id]
        mock_release_cuda_memory.assert_called_once()

    def test_unload_model_that_is_not_loaded(self, fxt_worker, fxt_unload_queue, mock_release_cuda_memory):
        fxt_unload_queue.put(uuid4())

        fxt_worker._handle_model_unload()

        assert fxt_unload_queue.empty()
        mock_release_cuda_memory.assert_not_called()

    def test_unload_without_stream(self, fxt_worker, fxt_unload_queue, mock_release_cuda_memory):
        """Models are unloaded even if there is no frame to process."""
        model_id = uuid4()
        fxt_worker._cached_models = {model_id: MagicMock()}
        fxt_unload_queue.put(model_id)
        fxt_worker._frame_queue.get.side_effect = queue.Empty

        with (
            patch.object(fxt_worker, "should_stop", side_effect=[False, True]),
            patch.object(fxt_worker, "_get_active_model", return_value=None),
            patch.object(fxt_worker, "_model_refresh_daemon", new=MagicMock(return_value=asyncio.sleep(0))),
        ):
            asyncio.run(fxt_worker.run_loop())

        assert fxt_worker._cached_models == {}


def test_encode_frame_keeps_colors(fxt_worker):
    """Stream frames are RGB, like the images the models are trained on."""
    frame = np.full((16, 16, 3), (200, 100, 20), dtype=np.uint8)

    encoded = asyncio.run(fxt_worker._encode_frame(frame))

    assert np.allclose(np.array(Image.open(BytesIO(encoded))), frame, atol=5)
