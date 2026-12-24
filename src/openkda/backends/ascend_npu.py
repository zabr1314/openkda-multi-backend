# Copyright 2026 OpenKDA Contributors
# SPDX-License-Identifier: Apache-2.0

"""Huawei Ascend NPU backend for OpenKDA (Ascend 910B4 / 910B3 / 910C / 950)."""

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

_NPU_CHIP_ROW_RE = re.compile(
    r"\|\s*(\d+)\s+(910\S*|950\S*|Ascend\S*|310\S*)\s*\|\s*(\S+)\s*\|\s*(?:[\d.]+|NA|N/A)\s+(?:[\d.]+|NA|N/A)[^|]*\|"
)
_NPU_MEM_ROW_RE = re.compile(
    r"\|\s*\d+\s+\S+\s*\|\s*\S+\s*\|\s*(\d+)\s+(\d+)\s*/\s*(\d+)\s+(\d+)\s*/\s*(\d+)\s*\|"
)


def parse_npu_smi(raw: str) -> list[DeviceInfo]:
    """Parse ``npu-smi info`` text output into normalized DeviceInfo records."""
    chip_rows = _NPU_CHIP_ROW_RE.findall(raw)
    mem_rows = _NPU_MEM_ROW_RE.findall(raw)
    devices: list[DeviceInfo] = []
    for idx, (npu_id_s, chip_name, _health) in enumerate(chip_rows):
        ai_core_pct = 0
        used_mb = 0
        total_mb = 65536
        if idx < len(mem_rows):
            ai_core_pct = int(mem_rows[idx][0])
            # HBM usage columns are (hbm_used, hbm_total) on Ascend 910B/C
            hbm_used = int(mem_rows[idx][3])
            hbm_total = int(mem_rows[idx][4])
            if hbm_total > 0:
                used_mb, total_mb = hbm_used, hbm_total
            else:
                used_mb, total_mb = int(mem_rows[idx][1]), int(mem_rows[idx][2])
        norm_name = chip_name if chip_name.startswith("Ascend") else f"Ascend {chip_name}"
        low = norm_name.lower()
        cus = 20 if "910b4" in low else (24 if "910b" in low else 32)
        arch = "ascend910b4" if "910b4" in low else ("ascend950" if "950" in low else "ascend910b")
        devices.append(
            DeviceInfo(
                vendor="ascend_npu",
                index=int(npu_id_s),
                name=norm_name,
                arch=arch,
                uuid=f"npu-{npu_id_s}",
                total_memory_mb=total_mb,
                used_memory_mb=used_mb,
                utilization_pct=ai_core_pct,
                compute_units=cus,
                shared_memory_bytes=196608,  # 192 KB Unified Buffer (UB) per AI Core on 910B
                l2_cache_bytes=192 * 1024 * 1024,
                unified_memory=False,
                wave_size=64,
            )
        )
    return devices


class AscendNPUBackend:
    """Hardware backend for Huawei Ascend 910B / 910C / 950 NPUs (CANN + Triton-Ascend)."""

    vendor: VendorKind = "ascend_npu"
    visible_devices_env: str = "ASCEND_RT_VISIBLE_DEVICES"
    torch_device_type: str = "npu"

    def is_available(self) -> bool:
        if shutil.which("npu-smi") is not None:
            return True
        try:
            import torch

            return hasattr(torch, "npu") and torch.npu.is_available()
        except (ImportError, RuntimeError):
            return False

    def _query_via_torch(self) -> list[DeviceInfo]:
        try:
            import torch

            if not (hasattr(torch, "npu") and torch.npu.is_available()):
                return []
            devices: list[DeviceInfo] = []
            for idx in range(torch.npu.device_count()):
                name = str(torch.npu.get_device_name(idx))
                low = name.lower()
                arch = "ascend910b4" if "910b4" in low else ("ascend950" if "950" in low else "ascend910b")
                props = torch.npu.get_device_properties(idx)
                total_mb = int(getattr(props, "total_memory", 0) // (1024 * 1024))
                devices.append(
                    DeviceInfo(
                        vendor="ascend_npu",
                        index=idx,
                        name=name,
                        arch=arch,
                        uuid=f"npu-{idx}",
                        total_memory_mb=total_mb,
                        compute_units=20 if "910b4" in low else 24,
                        shared_memory_bytes=196608,
                        l2_cache_bytes=192 * 1024 * 1024,
                        wave_size=64,
                    )
                )
            return devices
        except (ImportError, RuntimeError):
            return []

    def query_devices(self) -> list[DeviceInfo]:
        if shutil.which("npu-smi"):
            proc = subprocess.run(
                ["npu-smi", "info"],
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                devices = parse_npu_smi(proc.stdout)
                if devices:
                    return devices
        return self._query_via_torch()

    def select_least_loaded(
        self, env: Mapping[str, str] | None = None
    ) -> DeviceInfo:
        devices = self.query_devices()
        if not devices:
            raise RuntimeError("No Huawei Ascend NPUs detected via npu-smi or torch.npu.")
        env_map = env if env is not None else os.environ
        raw_vis = env_map.get("ASCEND_RT_VISIBLE_DEVICES", "").strip()
        if raw_vis:
            allowed = {tok.strip() for tok in raw_vis.split(",") if tok.strip()}
            filtered = [d for d in devices if str(d.index) in allowed or d.uuid in allowed]
            if not filtered:
                raise RuntimeError(
                    f"ASCEND_RT_VISIBLE_DEVICES={raw_vis!r} matched 0 Ascend NPUs"
                )
            devices = filtered
        return min(devices, key=lambda d: (d.used_memory_mb, d.utilization_pct, d.index))

    def l2_flush_bytes(self, device: DeviceInfo) -> int:
        return max(64 * 1024 * 1024, min(device.l2_cache_bytes * 2, 384 * 1024 * 1024))

    def lock_clock(self, device_index: int, mhz: int) -> ClockControlResult:
        return ClockControlResult(
            supported=False,
            applied=False,
            reason="Ascend container runtime manages AI Core frequency at host driver level; use paired ABBA timing",
        )

    def reset_clock(self, device_index: int) -> ClockControlResult:
        return ClockControlResult(supported=False, applied=False)

    def profiler_plan(self, output_path: str) -> ProfilerPlan:
        if shutil.which("msprof"):
            return ProfilerPlan(
                tool="msprof",
                available=True,
                command_prefix=("msprof", f"--output={output_path}"),
                artifact_suffix=".csv",
                notes="Huawei CANN msprof AI Core profiler (pass target via --application=<cmd>)",
            )
        return ProfilerPlan(
            tool="torch.npu.Event",
            available=True,
            command_prefix=(),
            artifact_suffix=".jsonl",
            notes="Paired ABBA NPU-event timing with cold-L2 flush",
        )

    def supported_languages(self) -> Sequence[LanguageProfile]:
        return (
            LanguageProfile(
                name="triton_ascend",
                title="Triton (Ascend CANN / BiShengIR)",
                vendor="ascend_npu",
                compiler="triton-ascend",
                authoring_scope="Write @triton.jit kernels respecting 192 KB Unified Buffer (UB) per AI Core.",
                language_rule=(
                    "Keep per-core UB working set <= 192 KB (prefer multibuffer=False when UB tight); "
                    "fuse vector memory-bound epilogues (KDA/GDN/L2Norm) across 20-32 AI Cores."
                ),
                extra_hints=(
                    "Align vector tiles to 32-byte UB boundaries and avoid host-CPU .item() syncs inside loops.",
                    "Avoid tiny grids under-utilizing AI Cores; tile outer batch/head/token dimensions cleanly.",
                ),
            ),
            LanguageProfile(
                name="tilelang_ascend",
                title="TileLang (Ascend NPU)",
                vendor="ascend_npu",
                compiler="tilelang-ascend",
                authoring_scope="Author TileLang kernels targeting Ascend Cube/Vector pipelines.",
                language_rule="Respect UB/L1/L0 buffer alignment (32-byte fractal/vector alignment).",
            ),
        )

    def container_runtime_flags(self, gpu_ids: Sequence[int]) -> list[str]:
        flags = ["--device=/dev/davinci_manager", "--device=/dev/devmm_svm", "--device=/dev/hisi_hdc"]
        for gid in gpu_ids:
            flags.append(f"--device=/dev/davinci{gid}")
        if gpu_ids:
            flags.extend(["-e", f"ASCEND_RT_VISIBLE_DEVICES={','.join(str(i) for i in gpu_ids)}"])
        return flags
