# Copyright 2026 OpenKDA Contributors
# SPDX-License-Identifier: Apache-2.0

"""MetaX MACA backend for OpenKDA (hardware-validated on 64GB MetaX C550)."""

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

_MX_DRIVER_RE = re.compile(r"Kernel Mode Driver Version:\s*([0-9.]+)")
_MX_MACA_RE = re.compile(r"MACA Version:\s*([0-9.]+)")
_MX_GPU_ROW_RE = re.compile(
    r"\|\s*(\d+)\s+(MetaX\s+\S+)\s+\|\s*\d+\s+\S+\s+\|\s*(\S+)\s+\|\s*(\d+)%\s+(\S+)\s*\|"
)
_MX_MEM_ROW_RE = re.compile(r"\|\s*\d+W\s*/\s*\d+W\s*\|\s*\d+C\s+\S+\s*\|\s*(\d+)/(\d+)\s*MiB")


def parse_mx_smi(raw: str) -> list[DeviceInfo]:
    """Parse ``mx-smi`` text output into normalized DeviceInfo records."""
    drv_m = _MX_DRIVER_RE.search(raw)
    maca_m = _MX_MACA_RE.search(raw)
    driver = drv_m.group(1) if drv_m else ""
    sdk = maca_m.group(1) if maca_m else ""

    gpu_rows = _MX_GPU_ROW_RE.findall(raw)
    mem_rows = _MX_MEM_ROW_RE.findall(raw)
    devices: list[DeviceInfo] = []
    for i, (idx_s, name, bus_id, util_s, _sgpu) in enumerate(gpu_rows):
        used_mb, total_mb = (int(mem_rows[i][0]), int(mem_rows[i][1])) if i < len(mem_rows) else (0, 65536)
        devices.append(
            DeviceInfo(
                vendor="metax_maca",
                index=int(idx_s),
                name=name.strip(),
                arch="maca_80",
                uuid=bus_id,
                total_memory_mb=total_mb,
                used_memory_mb=used_mb,
                utilization_pct=int(util_s),
                compute_units=104,
                shared_memory_bytes=65536,  # Hardware-verified on C550: 65,536 bytes/AP
                l2_cache_bytes=8 * 1024 * 1024,  # Hardware-verified on C550: 8 MB L2
                unified_memory=False,
                wave_size=64,
                driver_version=driver,
                sdk_version=sdk,
            )
        )
    return devices


class MetaXMACABackend:
    """Hardware backend for MetaX C500 / C550 / C588 GPUs via MACA + Triton."""

    vendor: VendorKind = "metax_maca"
    visible_devices_env: str = "CUDA_VISIBLE_DEVICES"
    torch_device_type: str = "cuda"

    def is_available(self) -> bool:
        return shutil.which("mx-smi") is not None

    def query_devices(self) -> list[DeviceInfo]:
        if not self.is_available():
            return []
        proc = subprocess.run(
            ["mx-smi"], capture_output=True, text=True, timeout=20, check=False
        )
        if proc.returncode != 0:
            return []
        return parse_mx_smi(proc.stdout)

    def select_least_loaded(
        self, env: Mapping[str, str] | None = None
    ) -> DeviceInfo:
        devices = self.query_devices()
        if not devices:
            raise RuntimeError("No MetaX MACA GPUs detected via mx-smi.")
        env_map = env if env is not None else os.environ
        raw_vis = env_map.get("CUDA_VISIBLE_DEVICES", "").strip()
        if raw_vis:
            allowed = {tok.strip() for tok in raw_vis.split(",") if tok.strip()}
            filtered = [d for d in devices if str(d.index) in allowed or d.uuid in allowed]
            if not filtered:
                raise RuntimeError(
                    f"CUDA_VISIBLE_DEVICES={raw_vis!r} matched 0 MetaX MACA GPUs"
                )
            devices = filtered
        return min(devices, key=lambda d: (d.used_memory_mb, d.utilization_pct, d.index))

    def l2_flush_bytes(self, device: DeviceInfo) -> int:
        # C550 has 8 MB L2 cache -> 32 MB flush tensor cleanly evicts all L2 lines.
        return max(32 * 1024 * 1024, device.l2_cache_bytes * 4)

    def lock_clock(self, device_index: int, mhz: int) -> ClockControlResult:
        return ClockControlResult(
            supported=False,
            applied=False,
            reason="MetaX container runtime does not expose host clock locking; use paired ABBA timing",
        )

    def reset_clock(self, device_index: int) -> ClockControlResult:
        return ClockControlResult(supported=False, applied=False)

    def profiler_plan(self, output_path: str) -> ProfilerPlan:
        if shutil.which("mcpti") or shutil.which("mxprof"):
            tool = "mxprof" if shutil.which("mxprof") else "mcpti"
            return ProfilerPlan(
                tool=tool,
                available=True,
                command_prefix=(tool, "-o", output_path, "--"),
                artifact_suffix=".json",
                notes="MetaX native profiler",
            )
        return ProfilerPlan(
            tool="torch.cuda.Event",
            available=True,
            command_prefix=(),
            artifact_suffix=".jsonl",
            notes="Paired ABBA CUDA-event timing with 32 MB L2 flush",
        )

    def supported_languages(self) -> Sequence[LanguageProfile]:
        return (
            LanguageProfile(
                name="triton_metax",
                title="Triton (MetaX MACA)",
                vendor="metax_maca",
                compiler="triton-maca",
                authoring_scope="Write @triton.jit kernels tuned for MetaX C550/C500 (wave64, 64KB SRAM/AP).",
                language_rule=(
                    "Avoid input_precision='ieee' on 16-bit tl.dot (use allow_tf32=False); "
                    "keep shared memory <= 65,536 bytes (prefer BLOCK_N=16 with num_stages=2 for D=128); "
                    "avoid num_warps=8 on D=128 tl.dot on Triton 3.6 MACA builds."
                ),
                extra_hints=(
                    "Verified on MetaX C550 64GB: GQA-packed extend_attention achieved 13.84x vs generic (20.22x official geomean vs Torch ref).",
                    "Prefer coalesced [BLOCK_N, BLOCK_D] K loads + tl.trans(k) over strided [BLOCK_D, BLOCK_N] loads.",
                ),
            ),
            LanguageProfile(
                name="tilelang_metax",
                title="TileLang (MetaX MACA)",
                vendor="metax_maca",
                compiler="tilelang",
                authoring_scope="Author TileLang kernels targeting MetaX MACA backend (TileOPs-Metax).",
                language_rule="Complete TileLang compilation before timed execution.",
            ),
        )

    def container_runtime_flags(self, gpu_ids: Sequence[int]) -> list[str]:
        flags = ["--device=/dev/mxcd", "--device=/dev/dri", "--ipc=host"]
        if gpu_ids:
            flags.extend(["-e", f"CUDA_VISIBLE_DEVICES={','.join(str(i) for i in gpu_ids)}"])
        return flags
