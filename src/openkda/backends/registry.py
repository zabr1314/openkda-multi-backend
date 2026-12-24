# Copyright 2026 OpenKDA Contributors
# SPDX-License-Identifier: Apache-2.0

"""Backend registry and zero-pynvml auto-detection for OpenKDA."""

from __future__ import annotations

import shutil
from collections.abc import Callable, Mapping

from .amd_rocm import AMDROCmBackend
from .ascend_npu import AscendNPUBackend
from .base import HardwareBackend, VendorKind
from .metax_maca import MetaXMACABackend
from .nvidia_cuda import NVIDIACUDABackend


def _all_backends() -> dict[VendorKind, HardwareBackend]:
    return {
        "amd_rocm": AMDROCmBackend(),
        "metax_maca": MetaXMACABackend(),
        "ascend_npu": AscendNPUBackend(),
        "nvidia_cuda": NVIDIACUDABackend(),
    }


def detect_backend(
    preferred: VendorKind | None = None,
    which_fn: Callable[[str], str | None] = shutil.which,
) -> HardwareBackend:
    """Resolve the active hardware backend without requiring nvidia-ml-py.

    Detection priority intentionally probes non-NVIDIA stacks first so that
    CUDA-compatibility layers (MetaX MACA / AMD HIP) are never misidentified
    as native NVIDIA CUDA.
    """
    backends = _all_backends()
    if preferred is not None:
        if preferred in backends:
            return backends[preferred]
        raise ValueError(f"Unsupported backend: {preferred!r}")

    if which_fn("mx-smi"):
        return backends["metax_maca"]
    if which_fn("amd-smi") or which_fn("rocm-smi") or which_fn("rocminfo"):
        return backends["amd_rocm"]
    if which_fn("npu-smi"):
        return backends["ascend_npu"]
    if which_fn("nvidia-smi"):
        return backends["nvidia_cuda"]

    # Fallback probe via PyTorch runtime when SMI tools are absent in containers
    for key in ("metax_maca", "amd_rocm", "ascend_npu", "nvidia_cuda"):
        candidate = backends[key]
        if candidate.is_available():
            return candidate
    raise RuntimeError(
        "No supported accelerator detected "
        "(checked mx-smi, amd-smi, rocm-smi, rocminfo, npu-smi, nvidia-smi)."
    )


def list_backends() -> Mapping[VendorKind, HardwareBackend]:
    return _all_backends()
