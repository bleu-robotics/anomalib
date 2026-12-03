#!/bin/sh
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#
# Packages for aligning parts with their CAD (src/alignment), installed into the backend's environment after
# `uv sync`. sam2 is only published as source, built against the installed torch (without its optional CUDA
# extension), so it cannot be locked with the other dependencies.
set -eu
cd "$(dirname "$0")"
PYTHON=.venv/bin/python
uv pip install --python "$PYTHON" trimesh==5.2.2 embreex==4.4.0.post1 hydra-core==1.3.8 iopath==0.1.10
SAM2_BUILD_CUDA=0 uv pip install --python "$PYTHON" --no-build-isolation --no-deps sam2==1.1.0
