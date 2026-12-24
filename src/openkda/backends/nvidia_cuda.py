# Copyright 2026 OpenKDA Contributors
# SPDX-License-Identifier: Apache-2.0

"""NVIDIA CUDA backend for OpenKDA using zero-pynvml CLI probing (nvidia-smi / ncu)."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from collections.abc import Mapping, Sequence

from .base import (
    ClockControlResult,
    DeviceInfo,
    LanguageProfile,
    ProfilerPlan,
    VendorKind,
)

_CAP_L2_MB: dict[int, int] = {
    12: 96,   # Blackwell consumer (SM120)
    10: 128,  # Blackwell datacenter (SM100)
    9: 50,    # Hopper (SM90)
    8: 40,    # Ampere / Ada (SM80/89)
}

_CAP_SMEM_BYTES: dict[int, int] = {
    12: 101376,
    10: 232448,
    9: 232448,
    8: 166912,
}


def _safe_int(raw: str, default: int = 0) -> int:
    m = re.search(r"(\d+(?:\.\d+)?)", raw)
    return int(float(m.group(1))) if m else default


def parse_nvidia_smi_csv(raw: str) -> list[DeviceInfo]:
    """Parse ``nvidia-smi --query-gpu=... --format=csv,noheader,nounits`` output."""
    devices: list[DeviceInfo] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        cols = [c.strip() for c in line.split(",")]
        if len(cols) < 7:
            continue
        idx = _safe_int(cols[0], len(devices))
        name = cols[1]
        uuid = cols[2]
        total_mb = _safe_int(cols[3], 0)
        used_mb = _safe_int(cols[4], 0)
        util_pct = _safe_int(cols[5], 0)
        cap_raw = cols[6]
        m = re.match(r"(\d+)\.(\d+)", cap_raw)
        major = int(m.group(1)) if m else 8
        minor = int(m.group(2)) if m else 0
        arch = f"sm_{major}{minor}"
        driver = cols[7] if len(cols) > 7 else ""
        devices.append(
            DeviceInfo(
                vendor="nvidia_cuda",
                index=idx,
                name=name,
                arch=arch,
                uuid=uuid,
                total_memory_mb=total_mb,
                used_memory_mb=used_mb,
                utilization_pct=util_pct,
                compute_units=132 if major >= 9 else 108,
                shared_memory_bytes=_CAP_SMEM_BYTES.get(major, 101376),
                l2_cache_bytes=_CAP_L2_MB.get(major, 40) * 1024 * 1024,
                unified_memory=False,
                wave_size=32,
                driver_version=driver,
            )
        )
    return devices


class NVIDIACUDABackend:
    """Hardware backend for NVIDIA Hopper/Blackwell/Ampere GPUs without pynvml dependency."""

    vendor: VendorKind = "nvidia_cuda"
    visible_devices_env: str = "CUDA_VISIBLE_DEVICES"
    torch_device_type: str = "cuda"

    def is_available(self) -> bool:
        return shutil.which("nvidia-smi") is not None

    def query_devices(self) -> list[DeviceInfo]:
        if not self.is_available():
            return []
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,uuid,memory.total,memory.used,utilization.gpu,compute_cap,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return []
        return parse_nvidia_smi_csv(proc.stdout)

    def select_least_loaded(
        self, env: Mapping[str, str] | None = None
    ) -> DeviceInfo:
        devices = self.query_devices()
        if not devices:
            raise RuntimeError("No NVIDIA CUDA GPUs detected via nvidia-smi.")
        env_map = env if env is not None else os.environ
        raw_vis = env_map.get("CUDA_VISIBLE_DEVICES", "").strip()
        if raw_vis:
            allowed = {tok.strip() for tok in raw_vis.split(",") if tok.strip()}
            filtered = [d for d in devices if str(d.index) in allowed or d.uuid in allowed]
            if not filtered:
                raise RuntimeError(
                    f"CUDA_VISIBLE_DEVICES={raw_vis!r} matched 0 NVIDIA CUDA GPUs"
                )
            devices = filtered
        return min(devices, key=lambda d: (d.used_memory_mb, d.utilization_pct, d.index))

    def l2_flush_bytes(self, device: DeviceInfo) -> int:
        return max(64 * 1024 * 1024, min(device.l2_cache_bytes * 2, 256 * 1024 * 1024))

    def lock_clock(self, device_index: int, mhz: int) -> ClockControlResult:
        if not self.is_available():
            return ClockControlResult(supported=False, applied=False, reason="nvidia-smi unavailable")
        proc = subprocess.run(
            ["nvidia-smi", "-i", str(device_index), "-lgc", f"{mhz},{mhz}"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if proc.returncode == 0:
            return ClockControlResult(supported=True, applied=True, clock_mhz=mhz)
        return ClockControlResult(
            supported=True,
            applied=False,
            reason=proc.stderr.strip() or proc.stdout.strip() or "clock lock requires root/CAP_SYS_ADMIN",
        )

    def reset_clock(self, device_index: int) -> ClockControlResult:
        if not self.is_available():
            return ClockControlResult(supported=False, applied=False)
        proc = subprocess.run(
            ["nvidia-smi", "-i", str(device_index), "-rgc"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        return ClockControlResult(supported=True, applied=proc.returncode == 0)

    def profiler_plan(self, output_path: str) -> ProfilerPlan:
        if shutil.which("ncu"):
            return ProfilerPlan(
                tool="ncu",
                available=True,
                command_prefix=("ncu", "--set", "full", "-o", output_path),
                artifact_suffix=".ncu-rep",
                notes="NVIDIA Nsight Compute hardware counter profiler",
            )
        return ProfilerPlan(
            tool="torch.cuda.Event",
            available=True,
            command_prefix=(),
            artifact_suffix=".jsonl",
            notes="Paired ABBA CUDA-event timing with cold-L2 flush",
        )

    def supported_languages(self) -> Sequence[LanguageProfile]:
        return (
            LanguageProfile(
                name="triton",
                title="Triton (NVIDIA CUDA)",
                vendor="nvidia_cuda",
                compiler="triton",
                authoring_scope="Write @triton.jit kernels for Hopper/Blackwell/Ampere (Warp32, TMA, WGMMA).",
                language_rule="Prefer TMA tensor descriptors on SM90+ and guard maxnreg<=255 to avoid ptxas spills.",
            ),
            LanguageProfile(
                name="cuda",
                title="CUDA C++ / CuTe",
                vendor="nvidia_cuda",
                compiler="nvcc",
                authoring_scope="Author CUDA C++ / CUTLASS CuTe kernels for Hopper/Blackwell.",
                language_rule="Compile ahead-of-time or outside timed region.",
            ),
        )

    def container_runtime_flags(self, gpu_ids: Sequence[int]) -> list[str]:
        if gpu_ids:
            ids = ",".join(str(i) for i in gpu_ids)
            return ["--gpus", f"device={ids}", "-e", f"CUDA_VISIBLE_DEVICES={ids}"]
        return ["--gpus", "all"]
