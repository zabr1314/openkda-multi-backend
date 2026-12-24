# Copyright 2026 OpenKDA Contributors
# SPDX-License-Identifier: Apache-2.0

"""Hardware-agnostic backend protocol and data models for OpenKDA."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol, runtime_checkable

VendorKind = Literal["amd_rocm", "metax_maca", "ascend_npu", "nvidia_cuda", "cpu"]


@dataclass(frozen=True)
class DeviceInfo:
    """Normalized hardware telemetry snapshot for one accelerator."""

    vendor: VendorKind
    index: int
    name: str
    arch: str
    uuid: str = ""
    total_memory_mb: int = 0
    used_memory_mb: int = 0
    utilization_pct: int = 0
    compute_units: int = 0
    shared_memory_bytes: int = 65536
    l2_cache_bytes: int = 8 * 1024 * 1024
    unified_memory: bool = False
    wave_size: int = 64
    driver_version: str = ""
    sdk_version: str = ""


@dataclass(frozen=True)
class ClockControlResult:
    """Outcome of attempting to lock or reset device clocks."""

    supported: bool
    applied: bool
    clock_mhz: int | None = None
    reason: str = ""


@dataclass(frozen=True)
class ProfilerPlan:
    """Command template and artifact format for vendor hardware profiling."""

    tool: str
    available: bool
    command_prefix: tuple[str, ...] = ()
    artifact_suffix: str = ".csv"
    notes: str = ""


@dataclass(frozen=True)
class LanguageProfile:
    """Kernel-authoring contract for a specific backend + DSL pair."""

    name: str
    title: str
    vendor: VendorKind
    compiler: str
    authoring_scope: str
    language_rule: str
    extra_hints: tuple[str, ...] = field(default_factory=tuple)


@runtime_checkable
class HardwareBackend(Protocol):
    """Unified interface decoupling KDA from NVIDIA-only tooling."""

    vendor: VendorKind
    visible_devices_env: str
    torch_device_type: str

    def is_available(self) -> bool:
        """Return True if this hardware runtime/SMI is present on the host."""
        ...

    def query_devices(self) -> list[DeviceInfo]:
        """Enumerate visible accelerators with memory, arch, and cache specs."""
        ...

    def select_least_loaded(
        self, env: dict[str, str] | None = None
    ) -> DeviceInfo:
        """Pick the least-utilized visible accelerator respecting env masks."""
        ...

    def l2_flush_bytes(self, device: DeviceInfo) -> int:
        """Return safe cold-cache flush buffer size (unified-memory aware)."""
        ...

    def lock_clock(self, device_index: int, mhz: int) -> ClockControlResult:
        """Attempt host-side clock lock; degrade cleanly on APUs/containers."""
        ...

    def reset_clock(self, device_index: int) -> ClockControlResult:
        """Restore default dynamic clocking."""
        ...

    def profiler_plan(self, output_path: str) -> ProfilerPlan:
        """Build vendor profiler invocation (rocprofv3 / mcpti / ncu)."""
        ...

    def supported_languages(self) -> Sequence[LanguageProfile]:
        """Return supported kernel DSL profiles for this backend."""
        ...

    def container_runtime_flags(self, gpu_ids: Sequence[int]) -> list[str]:
        """Return Docker/container device passthrough flags (no --gpus lock-in)."""
        ...
