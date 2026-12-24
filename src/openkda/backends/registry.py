# Copyright 2026 OpenKDA Contributors
# SPDX-License-Identifier: Apache-2.0

"""Backend registry and auto-detection for OpenKDA."""

from __future__ import annotations

import shutil
from typing import Mapping

from .amd_rocm import AMDROCmBackend
from .base import HardwareBackend, VendorKind
from .metax_maca import MetaXMACABackend


def detect_backend(
    preferred: VendorKind | None = None,
    which_fn=shutil.which,
) -> HardwareBackend:
    """Resolve the active hardware backend without requiring nvidia-ml-py."""
    backends: dict[VendorKind, HardwareBackend] = {
        "amd_rocm": AMDROCmBackend(),
        "metax_maca": MetaXMACABackend(),
    }
    if preferred is not None:
        if preferred in backends:
            return backends[preferred]
        raise ValueError(f"Unsupported backend: {preferred!r}")

    # Deterministic priority order: MetaX -> AMD ROCm
    if which_fn("mx-smi"):
        return backends["metax_maca"]
    if which_fn("amd-smi") or which_fn("rocm-smi") or which_fn("rocminfo"):
        return backends["amd_rocm"]
    # Fallback probe via PyTorch runtime
    for candidate in (backends["metax_maca"], backends["amd_rocm"]):
        if candidate.is_available():
            return candidate
    raise RuntimeError(
        "No supported accelerator detected (checked mx-smi, amd-smi, rocm-smi, rocminfo)."
    )


def list_backends() -> Mapping[VendorKind, HardwareBackend]:
    return {
        "amd_rocm": AMDROCmBackend(),
        "metax_maca": MetaXMACABackend(),
    }
