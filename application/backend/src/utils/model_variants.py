# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
from typing import Any

# Models that are not a class of their own in anomalib, but another model with specific arguments
MODEL_VARIANTS: dict[str, tuple[str, dict[str, Any]]] = {
    "dinomaly2": ("dinomaly", {"use_context_recentering": True}),
}


def resolve_model_variant(architecture: str) -> tuple[str, dict[str, Any]]:
    """Get the name of the anomalib model of an architecture, and the arguments to create it with.

    The arguments are only needed to train a model: checkpoints store the arguments of their model.
    """
    return MODEL_VARIANTS.get(architecture, (architecture, {}))
