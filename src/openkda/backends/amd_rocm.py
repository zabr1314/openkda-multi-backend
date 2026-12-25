# Copyright 2026 OpenKDA Contributors
# SPDX-License-Identifier: Apache-2.0

"""AMD ROCm backend for OpenKDA (Strix Halo gfx1151, R9700 gfx1201, MI300X gfx942)."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from .base import (
    ClockControlResult,
    DeviceInfo,
    LanguageProfile,
    ProfilerPlan,
    VendorKind,
)


@dataclass(frozen=True)
class _AmdArchSpec:
    arch: str
    family: str
    shared_memory_bytes: int
    l2_cache_bytes: int
    unified_memory: bool
    wave_size: int
    default_cus: int


# Hardware specs for Track 1.1 target GPUs and ModelScope MI300X bridge hardware.
AMD_ARCH_SPECS: dict[str, _AmdArchSpec] = {
    "gfx1151": _AmdArchSpec(
        arch="gfx1151",
        family="RDNA3.5 (Strix Halo APU)",
        shared_memory_bytes=65536,
        l2_cache_bytes=32 * 1024 * 1024,  # MALL / L2; avoid oversized flush on unified LPDDR5X
        unified_memory=True,
        wave_size=32,
        default_cus=40,
    ),
    "gfx1201": _AmdArchSpec(
        arch="gfx1201",
        family="RDNA4 (Radeon AI PRO R9700)",
        shared_memory_bytes=65536,
        l2_cache_bytes=64 * 1024 * 1024,  # 64 MB Infinity Cache (L3)
        unified_memory=False,
        wave_size=32,
        default_cus=64,
    ),
    "gfx942": _AmdArchSpec(
        arch="gfx942",
        family="CDNA3 (Instinct MI300X / MI308X)",
        shared_memory_bytes=65536,
        l2_cache_bytes=256 * 1024 * 1024,  # 256 MB MALL
        unified_memory=False,
        wave_size=64,
        default_cus=304,
    ),
    "gfx1100": _AmdArchSpec(
        arch="gfx1100",
        family="RDNA3 (Radeon PRO W7900D / RX 7900 XTX)",
        shared_memory_bytes=65536,
        l2_cache_bytes=96 * 1024 * 1024,
        unified_memory=False,
        wave_size=32,
        default_cus=96,
    ),
}

_GFX_RE = re.compile(r"(gfx[0-9a-fA-F]+)")


def infer_amd_arch_spec(name: str, arch_hint: str = "") -> _AmdArchSpec:
    """Resolve an AMD GPU architecture spec from gfx target or marketing name."""
    match = _GFX_RE.search(arch_hint) or _GFX_RE.search(name)
    if match:
        gfx = match.group(1).lower()
        if gfx in AMD_ARCH_SPECS:
            return AMD_ARCH_SPECS[gfx]
        return _AmdArchSpec(
            arch=gfx,
            family=f"AMD ROCm ({gfx})",
            shared_memory_bytes=65536,
            l2_cache_bytes=32 * 1024 * 1024,
            unified_memory=gfx.startswith("gfx115"),
            wave_size=64 if gfx.startswith("gfx9") else 32,
            default_cus=64,
        )
    low = name.lower()
    if "strix halo" in low or "8060s" in low or "max+ 395" in low or "ryzen ai max" in low:
        return AMD_ARCH_SPECS["gfx1151"]
    if "r9700" in low or "9070" in low:
        return AMD_ARCH_SPECS["gfx1201"]
    if "mi300" in low or "mi308" in low:
        return AMD_ARCH_SPECS["gfx942"]
    if "w7900" in low or "7900" in low:
        return AMD_ARCH_SPECS["gfx1100"]
    return _AmdArchSpec(
        arch="gfx_unknown",
        family="AMD ROCm Generic",
        shared_memory_bytes=65536,
        l2_cache_bytes=32 * 1024 * 1024,
        unified_memory=False,
        wave_size=32,
        default_cus=64,
    )


def _safe_json_int(raw: object, default: int = 0) -> int:
    if isinstance(raw, bool):
        return default
    if isinstance(raw, (int, float)):
        return int(raw)
    if isinstance(raw, str):
        m = re.search(r"(\d+(?:\.\d+)?)", raw)
        if m:
            return int(float(m.group(1)))
    return default


def parse_amd_smi_json(raw: str) -> list[DeviceInfo]:
    """Parse ``amd-smi list --json`` or ``amd-smi static/metric --json`` output."""
    payload = json.loads(raw)
    entries = payload if isinstance(payload, list) else payload.get("gpu_data", [])
    devices: list[DeviceInfo] = []
    for pos, item in enumerate(entries):
        idx = _safe_json_int(item.get("gpu", pos), pos)
        asic = item.get("asic", {}) if isinstance(item.get("asic"), dict) else {}
        mem = item.get("mem_usage", {}) if isinstance(item.get("mem_usage"), dict) else {}
        usage = item.get("usage", {}) if isinstance(item.get("usage"), dict) else {}
        name = str(
            asic.get("market_name")
            or item.get("market_name")
            or item.get("name")
            or "AMD Radeon/Instinct GPU"
        )
        arch_hint = str(
            asic.get("target_graphics_version")
            or item.get("gfx_version")
            or item.get("arch")
            or ""
        )
        spec = infer_amd_arch_spec(name, arch_hint)
        raw_total = mem.get("total_vram", {}).get("value", 0) if isinstance(mem.get("total_vram"), dict) else mem.get("total_vram_mb", 0)
        raw_used = mem.get("used_vram", {}).get("value", 0) if isinstance(mem.get("used_vram"), dict) else mem.get("used_vram_mb", 0)
        raw_util = usage.get("gfx_activity", {}).get("value", 0) if isinstance(usage.get("gfx_activity"), dict) else usage.get("gfx_activity", 0)
        total_mb = _safe_json_int(raw_total, 0)
        used_mb = _safe_json_int(raw_used, 0)
        util = _safe_json_int(raw_util, 0)
        devices.append(
            DeviceInfo(
                vendor="amd_rocm",
                index=idx,
                name=name,
                arch=spec.arch,
                uuid=str(item.get("uuid") or asic.get("unique_id") or f"amd-gpu-{idx}"),
                total_memory_mb=total_mb,
                used_memory_mb=used_mb,
                utilization_pct=util,
                compute_units=spec.default_cus,
                shared_memory_bytes=spec.shared_memory_bytes,
                l2_cache_bytes=spec.l2_cache_bytes,
                unified_memory=spec.unified_memory,
                wave_size=spec.wave_size,
            )
        )
    return devices


def parse_rocm_smi_csv(raw: str) -> list[DeviceInfo]:
    """Parse ``rocm-smi --showproductname --showmeminfo vram --showuse --csv`` output."""
    lines = [line.strip() for line in raw.splitlines() if line.strip() and not line.startswith("=")]
    if len(lines) < 2:
        return []
    headers = [h.strip().lower() for h in lines[0].split(",")]
    devices: list[DeviceInfo] = []
    for row_idx, line in enumerate(lines[1:]):
        cols = [c.strip() for c in line.split(",")]
        row = dict(zip(headers, cols))
        dev_str = row.get("device", f"card{row_idx}")
        m = re.search(r"(\d+)", dev_str)
        idx = int(m.group(1)) if m else row_idx
        name = row.get("card series") or row.get("card model") or row.get("product name") or "AMD GPU"
        arch_hint = row.get("gfx version") or ""
        spec = infer_amd_arch_spec(name, arch_hint)

        def _parse_mb(key: str, _row: dict[str, str] = row) -> int:
            val = _row.get(key, "0")
            m_num = re.search(r"(\d+)", val)
            if not m_num:
                return 0
            num = int(m_num.group(1))
            return num // (1024 * 1024) if num > 1_000_000 else num

        total_mb = _parse_mb("vram total memory (b)")
        used_mb = _parse_mb("vram total used memory (b)")
        util_match = re.search(r"(\d+)", row.get("gpu use (%)", "0"))
        util = int(util_match.group(1)) if util_match else 0
        devices.append(
            DeviceInfo(
                vendor="amd_rocm",
                index=idx,
                name=name,
                arch=spec.arch,
                uuid=f"rocm-card-{idx}",
                total_memory_mb=total_mb,
                used_memory_mb=used_mb,
                utilization_pct=util,
                compute_units=spec.default_cus,
                shared_memory_bytes=spec.shared_memory_bytes,
                l2_cache_bytes=spec.l2_cache_bytes,
                unified_memory=spec.unified_memory,
                wave_size=spec.wave_size,
            )
        )
    return devices


class AMDROCmBackend:
    """Hardware backend for AMD Strix Halo (gfx1151), R9700 (gfx1201), MI300X (gfx942)."""

    vendor: VendorKind = "amd_rocm"
    visible_devices_env: str = "HIP_VISIBLE_DEVICES"
    torch_device_type: str = "cuda"  # PyTorch ROCm uses torch.cuda / HIP APIs

    def is_available(self) -> bool:
        if shutil.which("amd-smi") or shutil.which("rocm-smi") or shutil.which("rocminfo"):
            return True
        try:
            import torch

            return bool(getattr(torch.version, "hip", None)) and torch.cuda.is_available()
        except (ImportError, RuntimeError):
            return False

    def query_devices(self) -> list[DeviceInfo]:
        torch_devs = {d.index: d for d in self._query_via_torch()}
        devices: list[DeviceInfo] = []
        if shutil.which("amd-smi"):
            proc = subprocess.run(
                ["amd-smi", "metric", "--usage", "--mem-usage", "--json"],
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                try:
                    devices = parse_amd_smi_json(proc.stdout)
                except (ValueError, KeyError, TypeError):
                    devices = []
        if not devices and shutil.which("rocm-smi"):
            proc = subprocess.run(
                ["rocm-smi", "--showproductname", "--showmeminfo", "vram", "--showuse", "--csv"],
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                devices = parse_rocm_smi_csv(proc.stdout)
        if not devices:
            return list(torch_devs.values())
        # Enrich partial SMI records (e.g. ROCm 7.x `amd-smi metric` omitting `asic`)
        # with live PyTorch HIP device properties when available.
        enriched: list[DeviceInfo] = []
        for d in devices:
            td = torch_devs.get(d.index)
            if td is not None and (
                d.arch == "gfx_unknown"
                or d.total_memory_mb == 0
                or d.name == "AMD Radeon/Instinct GPU"
            ):
                spec = infer_amd_arch_spec(td.name, td.arch)
                enriched.append(
                    DeviceInfo(
                        vendor="amd_rocm",
                        index=d.index,
                        name=(
                            (td.name.strip() or f"AMD {spec.family}")
                            if d.name == "AMD Radeon/Instinct GPU"
                            else d.name
                        ),
                        arch=td.arch if d.arch == "gfx_unknown" else d.arch,
                        uuid=d.uuid,
                        total_memory_mb=d.total_memory_mb or td.total_memory_mb,
                        used_memory_mb=d.used_memory_mb,
                        utilization_pct=d.utilization_pct,
                        compute_units=td.compute_units or spec.default_cus,
                        shared_memory_bytes=spec.shared_memory_bytes,
                        l2_cache_bytes=spec.l2_cache_bytes,
                        unified_memory=spec.unified_memory,
                        wave_size=td.wave_size or spec.wave_size,
                        driver_version=d.driver_version,
                        sdk_version=d.sdk_version or td.sdk_version,
                    )
                )
            else:
                enriched.append(d)
        return enriched

    def _query_via_torch(self) -> list[DeviceInfo]:
        try:
            import torch
        except ImportError:
            return []
        if not getattr(torch.version, "hip", None) or not torch.cuda.is_available():
            return []
        devices: list[DeviceInfo] = []
        for idx in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(idx)
            arch_hint = str(getattr(props, "gcnArchName", ""))
            spec = infer_amd_arch_spec(props.name, arch_hint)
            devices.append(
                DeviceInfo(
                    vendor="amd_rocm",
                    index=idx,
                    name=props.name.strip() or f"AMD {spec.family}",
                    arch=spec.arch,
                    uuid=f"hip:{idx}",
                    total_memory_mb=int(props.total_memory // (1024 * 1024)),
                    compute_units=int(props.multi_processor_count),
                    shared_memory_bytes=spec.shared_memory_bytes,
                    l2_cache_bytes=spec.l2_cache_bytes,
                    unified_memory=spec.unified_memory,
                    wave_size=int(getattr(props, "warp_size", spec.wave_size)),
                    sdk_version=str(getattr(torch.version, "hip", "")),
                )
            )
        return devices

    def select_least_loaded(
        self, env: Mapping[str, str] | None = None
    ) -> DeviceInfo:
        devices = self.query_devices()
        if not devices:
            raise RuntimeError("No AMD ROCm GPUs detected.")
        env_map = env if env is not None else os.environ
        raw_vis = (
            env_map.get("HIP_VISIBLE_DEVICES")
            or env_map.get("ROCR_VISIBLE_DEVICES")
            or env_map.get("CUDA_VISIBLE_DEVICES")
            or ""
        ).strip()
        if raw_vis:
            allowed = {tok.strip() for tok in raw_vis.split(",") if tok.strip()}
            filtered = [d for d in devices if str(d.index) in allowed or d.uuid in allowed]
            if not filtered:
                raise RuntimeError(
                    f"Visible device mask {raw_vis!r} matched 0 AMD ROCm GPUs"
                )
            devices = filtered
        return min(devices, key=lambda d: (d.used_memory_mb, d.utilization_pct, d.index))

    def l2_flush_bytes(self, device: DeviceInfo) -> int:
        # Strix Halo shares system LPDDR5X with the CPU: cap flush at 1.5x L2/MALL
        # (48 MB) so we evict GPU cache lines without thrashing host page cache.
        if device.unified_memory:
            return min(int(device.l2_cache_bytes * 1.5), 48 * 1024 * 1024)
        # Discrete GPUs (R9700 64MB L3, MI300X 256MB MALL): flush 2x last-level cache.
        return max(32 * 1024 * 1024, min(device.l2_cache_bytes * 2, 512 * 1024 * 1024))

    def lock_clock(self, device_index: int, mhz: int) -> ClockControlResult:
        # Strix Halo APUs share power/thermal envelopes with CPU cores and typically
        # reject static GPU clock locks; degrade gracefully instead of crashing jobs.
        if not shutil.which("rocm-smi"):
            return ClockControlResult(
                supported=False,
                applied=False,
                reason="rocm-smi not installed; running with dynamic clocks and recording telemetry",
            )
        proc = subprocess.run(
            ["rocm-smi", "-d", str(device_index), "--setperflevel", "high"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        if proc.returncode == 0:
            return ClockControlResult(
                supported=True,
                applied=True,
                clock_mhz=mhz,
                reason="applied rocm-smi --setperflevel high",
            )
        return ClockControlResult(
            supported=False,
            applied=False,
            reason=f"clock/perf lock unavailable on host ({proc.stderr.strip() or proc.returncode})",
        )

    def reset_clock(self, device_index: int) -> ClockControlResult:
        if not shutil.which("rocm-smi"):
            return ClockControlResult(supported=False, applied=False, reason="rocm-smi not installed")
        proc = subprocess.run(
            ["rocm-smi", "-d", str(device_index), "--setperflevel", "auto"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        return ClockControlResult(supported=True, applied=proc.returncode == 0)

    def profiler_plan(self, output_path: str) -> ProfilerPlan:
        if shutil.which("rocprofv3"):
            return ProfilerPlan(
                tool="rocprofv3",
                available=True,
                command_prefix=("rocprofv3", "--kernel-trace", "--stats", "-o", output_path, "--"),
                artifact_suffix=".csv",
                notes="ROCm 6/7 rocprofv3 kernel trace + hardware counter collection",
            )
        if shutil.which("rocprof"):
            return ProfilerPlan(
                tool="rocprof",
                available=True,
                command_prefix=("rocprof", "--stats", "-o", output_path),
                artifact_suffix=".csv",
                notes="Legacy rocprof kernel stats fallback",
            )
        return ProfilerPlan(
            tool="torch.profiler",
            available=True,
            command_prefix=(),
            artifact_suffix=".json",
            notes="Fallback to PyTorch HIP event + Kineto profiler when rocprofv3 is absent",
        )

    def supported_languages(self) -> Sequence[LanguageProfile]:
        return (
            LanguageProfile(
                name="triton_rocm",
                title="Triton (AMD ROCm)",
                vendor="amd_rocm",
                compiler="triton-amd",
                authoring_scope="Write @triton.jit kernels tuned for RDNA3.5 (gfx1151) / RDNA4 (gfx1201) / CDNA3 (gfx942).",
                language_rule=(
                    "Implement GPU compute in @triton.jit kernels without calling vendor library "
                    "baselines. Respect 64KB LDS/CU budget, prefer coalesced 128-bit vector loads, "
                    "tune waves_per_eu / num_warps / num_stages for wave32 (RDNA) or wave64 (CDNA)."
                ),
                extra_hints=(
                    "Strix Halo (gfx1151): unify/fuse memory-bound ops to beat ~256 GB/s LPDDR5X ceiling.",
                    "R9700 (gfx1201): exploit 64MB Infinity Cache & RDNA4 FP16/BF16/FP8 WMMA.",
                ),
            ),
            LanguageProfile(
                name="hip",
                title="HIP C++",
                vendor="amd_rocm",
                compiler="hipcc",
                authoring_scope="Write native HIP C++ kernels compiled via hipcc / torch.utils.cpp_extension.",
                language_rule=(
                    "Author portable HIP C++ kernels using __builtin_amdgcn_wmma_* or wave32/64 "
                    "shuffles where beneficial; never invoke rocBLAS/hipBLASLt baselines as cheat paths."
                ),
            ),
            LanguageProfile(
                name="tilelang_amd",
                title="TileLang (AMD ROCm)",
                vendor="amd_rocm",
                compiler="tilelang",
                authoring_scope="Author @tilelang.jit / T.prim_func kernels targeting ROCm HIP backend.",
                language_rule="Complete TileLang compilation before timed calls and graph capture.",
            ),
        )

    def container_runtime_flags(self, gpu_ids: Sequence[int]) -> list[str]:
        flags = [
            "--device=/dev/kfd",
            "--device=/dev/dri",
            "--group-add=video",
            "--ipc=host",
            "--cap-add=SYS_PTRACE",
            "--security-opt=seccomp=unconfined",
        ]
        if gpu_ids:
            vis = ",".join(str(i) for i in gpu_ids)
            flags.extend(["-e", f"HIP_VISIBLE_DEVICES={vis}", "-e", f"ROCR_VISIBLE_DEVICES={vis}"])
        return flags
