# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import cv2
from loguru import logger

from entities.base_opencv_stream import BaseOpenCVStream
from pydantic_models import SourceType
from pydantic_models.source import UsbCameraSourceConfig

# Values of the V4L2 auto exposure control (V4L2_EXPOSURE_MANUAL and V4L2_EXPOSURE_APERTURE_PRIORITY)
V4L2_EXPOSURE_MANUAL = 1
V4L2_EXPOSURE_AUTO = 3
# V4L2 exposure times are in units of 100 microseconds
V4L2_EXPOSURE_UNITS_PER_MS = 10


class UsbCameraStream(BaseOpenCVStream):
    """Video stream implementation using USB camera via OpenCV."""

    def __init__(self, config: UsbCameraSourceConfig) -> None:
        """Initialize USB camera stream."""
        self._config = config
        super().__init__(source=config.device_id, source_type=SourceType.USB_CAMERA, device_id=config.device_id)

    def is_real_time(self) -> bool:
        return True

    def _initialize_capture(self) -> None:
        """Initialize the OpenCV VideoCapture, then apply the resolution, exposure and white balance."""
        super()._initialize_capture()
        self._set_resolution()
        if self.cap.getBackendName() == "V4L2":
            self._set_exposure()
            self._set_white_balance()
        elif self._config.exposure_ms is not None or self._config.white_balance is not None:
            # The units of these controls depend on the platform
            logger.warning("Fixed exposure and white balance are only supported on Linux, they are ignored")

    def _set_resolution(self) -> None:
        width, height = self._config.width, self._config.height
        if width is None or height is None:
            return
        # The camera only switches once both are set, so they can only be checked afterwards
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        actual = (int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        if actual != (width, height):
            logger.warning(f"Camera {self.source} does not support {width}x{height}, it uses {actual[0]}x{actual[1]}")

    def _set_exposure(self) -> None:
        if self._config.exposure_ms is None:
            # Cameras keep their settings after they are closed: a fixed exposure must be undone
            if self.cap.get(cv2.CAP_PROP_AUTO_EXPOSURE) == V4L2_EXPOSURE_MANUAL:
                self._set(cv2.CAP_PROP_AUTO_EXPOSURE, V4L2_EXPOSURE_AUTO, "automatic exposure")
            return
        self._set(cv2.CAP_PROP_AUTO_EXPOSURE, V4L2_EXPOSURE_MANUAL, "manual exposure")
        exposure = max(1, round(self._config.exposure_ms * V4L2_EXPOSURE_UNITS_PER_MS))
        self._set(cv2.CAP_PROP_EXPOSURE, exposure, "exposure")
        if self._config.gain is not None:
            self._set(cv2.CAP_PROP_GAIN, self._config.gain, "gain")

    def _set_white_balance(self) -> None:
        if self._config.white_balance is None:
            if self.cap.get(cv2.CAP_PROP_AUTO_WB) == 0:
                self._set(cv2.CAP_PROP_AUTO_WB, 1, "automatic white balance")
            return
        self._set(cv2.CAP_PROP_AUTO_WB, 0, "manual white balance")
        self._set(cv2.CAP_PROP_WB_TEMPERATURE, self._config.white_balance, "white balance")

    def _set(self, prop: int, value: int, name: str) -> None:
        """Set a property of the camera, and warn if the camera rejects or changes the value."""
        if not self.cap.set(prop, value):
            logger.warning(f"Camera {self.source} does not support setting its {name}")
        elif (actual := self.cap.get(prop)) != value:
            logger.warning(f"Camera {self.source} changed its {name} from {value} to {actual:g}")
