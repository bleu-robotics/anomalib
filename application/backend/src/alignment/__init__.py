# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Alignment of a part with its CAD: find the part, fit the CAD's pose, redraw the part from a standard camera.

Nothing is specific to a part: the inputs are a mesh in millimetres and the camera's focal length in pixels
(principal point at the image centre, no distortion).
"""
