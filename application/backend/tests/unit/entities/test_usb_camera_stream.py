# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import patch
from uuid import uuid4

import cv2
import pytest
from pydantic import ValidationError

from entities.usb_camera_stream import UsbCameraStream
from pydantic_models.source import SourceType, UsbCameraSourceConfig
from repositories.mappers import SourceMapper

AUTOMATIC = {cv2.CAP_PROP_AUTO_EXPOSURE: 3, cv2.CAP_PROP_AUTO_WB: 1}


class FakeCapture:
    """A camera which keeps the properties it is given, unless they are not supported."""

    def __init__(self, properties: dict | None = None, backend: str = "V4L2", unsupported: tuple = ()):
        self.properties = {
            cv2.CAP_PROP_FRAME_WIDTH: 640,
            cv2.CAP_PROP_FRAME_HEIGHT: 480,
            **AUTOMATIC,
            **(properties or {}),
        }
        self.backend = backend
        self.unsupported = unsupported
        self.calls: list[tuple[int, float]] = []

    def isOpened(self):  # noqa: N802
        return True

    def getBackendName(self):  # noqa: N802
        return self.backend

    def get(self, prop):
        return float(self.properties.get(prop, 0))

    def set(self, prop, value):
        self.calls.append((prop, value))
        if prop in self.unsupported:
            return False
        self.properties[prop] = value
        return True


def make_config(**settings) -> UsbCameraSourceConfig:
    return UsbCameraSourceConfig(
        id=uuid4(), project_id=uuid4(), source_type=SourceType.USB_CAMERA, device_id=4, **settings
    )


def open_stream(capture: FakeCapture, **settings) -> None:
    with patch("entities.base_opencv_stream.cv2.VideoCapture", return_value=capture) as video_capture:
        UsbCameraStream(config=make_config(**settings))
    video_capture.assert_called_once_with(4)


class TestUsbCameraStream:
    def test_default_settings_leave_the_camera_untouched(self):
        capture = FakeCapture()
        open_stream(capture)
        assert capture.calls == []

    def test_resolution(self):
        capture = FakeCapture()
        open_stream(capture, width=1920, height=1080)
        assert capture.calls == [(cv2.CAP_PROP_FRAME_WIDTH, 1920), (cv2.CAP_PROP_FRAME_HEIGHT, 1080)]

    def test_fixed_exposure_and_white_balance(self):
        """Automatic modes are turned off before the values are set, as cameras reject them otherwise."""
        capture = FakeCapture()
        open_stream(capture, exposure_ms=16.6, gain=16, white_balance=4600)
        assert capture.calls == [
            (cv2.CAP_PROP_AUTO_EXPOSURE, 1),
            (cv2.CAP_PROP_EXPOSURE, 166),
            (cv2.CAP_PROP_GAIN, 16),
            (cv2.CAP_PROP_AUTO_WB, 0),
            (cv2.CAP_PROP_WB_TEMPERATURE, 4600),
        ]

    def test_automatic_settings_are_restored(self):
        capture = FakeCapture({cv2.CAP_PROP_AUTO_EXPOSURE: 1, cv2.CAP_PROP_AUTO_WB: 0})
        open_stream(capture)
        assert capture.calls == [(cv2.CAP_PROP_AUTO_EXPOSURE, 3), (cv2.CAP_PROP_AUTO_WB, 1)]

    def test_unsupported_setting_does_not_stop_the_stream(self):
        capture = FakeCapture(unsupported=(cv2.CAP_PROP_EXPOSURE, cv2.CAP_PROP_FRAME_WIDTH))
        with patch("entities.usb_camera_stream.logger") as logger:
            open_stream(capture, width=1920, height=1080, exposure_ms=20)
        messages = [call.args[0] for call in logger.warning.call_args_list]
        assert messages == [
            "Camera 4 does not support 1920x1080, it uses 640x1080",
            "Camera 4 does not support setting its exposure",
        ]

    def test_exposure_is_ignored_on_other_platforms(self):
        capture = FakeCapture(backend="MSMF")
        with patch("entities.usb_camera_stream.logger") as logger:
            open_stream(capture, width=1280, height=720, exposure_ms=20)
        logger.warning.assert_called_once()
        assert capture.calls == [(cv2.CAP_PROP_FRAME_WIDTH, 1280), (cv2.CAP_PROP_FRAME_HEIGHT, 720)]


class TestUsbCameraSourceConfig:
    @pytest.mark.parametrize(
        "settings", [{"width": 1920}, {"height": 1080}, {"exposure_ms": 0}, {"gain": -1}, {"white_balance": 0}]
    )
    def test_invalid_settings(self, settings):
        with pytest.raises(ValidationError):
            make_config(**settings)

    @pytest.mark.parametrize(
        "settings",
        [{}, {"width": 1920, "height": 1080, "exposure_ms": 16.6, "gain": 16, "white_balance": 4600}],
    )
    def test_settings_are_stored(self, settings):
        config = make_config(**settings)
        schema = SourceMapper.to_schema(config)
        assert schema.config_data == {"device_id": 4, **settings}
        assert SourceMapper.from_schema(schema) == config
