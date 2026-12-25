# Copyright 2026 OpenKDA Contributors
# SPDX-License-Identifier: Apache-2.0

"""AMD ``rocprofv3`` CSV/JSON counter parser and hardware bottleneck advisor.

Parses real ROCm 6.x / 7.x ``rocprofv3 --kernel-trace --stats --pmc`` outputs
without third-party dependencies and translates hardware counters (VGPR/SGPR,
LDS usage, scratch spills, TCC L2 hit rate, HBM fetch/write bytes, VALU/memory
busy percentages) into structured optimization directives for OpenKDA's
evolutionary kernel agent.
"""

from __future__ import annotations

import csv
import io
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..backends.base import DeviceInfo
from ..judge.isolated_judge import JudgeReport


@dataclass(frozen=True)
class KernelProfileEntry:
    """Normalized per-kernel telemetry parsed from ``rocprofv3`` outputs."""

    name: str
    calls: int = 1
    total_duration_ns: float = 0.0
    avg_duration_ns: float = 0.0
    min_duration_ns: float = 0.0
    max_duration_ns: float = 0.0
    percentage: float = 0.0
    lds_bytes: int = 0
    scratch_bytes: int = 0
    vgpr_count: int = 0
    sgpr_count: int = 0
    workgroup_size: int = 0
    grid_workgroups: int = 0
    counters: dict[str, float] = field(default_factory=dict)

    @property
    def avg_duration_us(self) -> float:
        if self.avg_duration_ns > 0.0:
            return self.avg_duration_ns / 1000.0
        if self.calls > 0 and self.total_duration_ns > 0.0:
            return (self.total_duration_ns / self.calls) / 1000.0
        return 0.0


@dataclass(frozen=True)
class RocprofReport:
    """Aggregated AMD ``rocprofv3`` diagnosis with bottleneck classification."""

    kernels: tuple[KernelProfileEntry, ...]
    primary_kernel: KernelProfileEntry | None
    bottleneck: str
    achieved_bw_gbps: float | None
    l2_hit_rate_pct: float | None
    lds_utilization_pct: float | None
    directives: tuple[str, ...] = ()
    source_files: tuple[str, ...] = ()


def _clean_key(key: str) -> str:
    return "".join(ch for ch in key.strip().lower() if ch.isalnum())


def _pick_str(row: Mapping[str, str], aliases: Sequence[str], default: str = "") -> str:
    norm = {_clean_key(k): v for k, v in row.items() if k is not None}
    for alias in aliases:
        val = norm.get(_clean_key(alias))
        if val is not None and str(val).strip() != "":
            return str(val).strip()
    return default


def _pick_float(row: Mapping[str, str], aliases: Sequence[str], default: float = 0.0) -> float:
    raw = _pick_str(row, aliases, "")
    if not raw:
        return default
    cleaned = raw.rstrip("%").replace(",", "").strip()
    try:
        val = float(cleaned)
        return val if math.isfinite(val) else default
    except ValueError:
        return default


def _pick_int(row: Mapping[str, str], aliases: Sequence[str], default: int = 0) -> int:
    return round(_pick_float(row, aliases, float(default)))


def parse_rocprofv3_kernel_stats_csv(raw_csv: str) -> list[KernelProfileEntry]:
    """Parse ``rocprofv3 --stats`` ``*_kernel_stats.csv`` output."""
    reader = csv.DictReader(io.StringIO(raw_csv.strip()))
    entries: list[KernelProfileEntry] = []
    for row in reader:
        name = _pick_str(row, ("Name", "KernelName", "Kernel_Name"))
        if not name:
            continue
        calls = max(1, _pick_int(row, ("Calls", "Count"), 1))
        total_ns = _pick_float(row, ("TotalDurationNs", "Total_Duration_Ns", "TotalNs"))
        avg_ns = _pick_float(row, ("AverageNs", "AvgNs", "Average_Duration_Ns"))
        if avg_ns <= 0.0 and total_ns > 0.0:
            avg_ns = total_ns / calls
        if total_ns <= 0.0 and avg_ns > 0.0:
            total_ns = avg_ns * calls
        entries.append(
            KernelProfileEntry(
                name=name,
                calls=calls,
                total_duration_ns=total_ns,
                avg_duration_ns=avg_ns,
                min_duration_ns=_pick_float(row, ("MinNs", "Min_Duration_Ns")),
                max_duration_ns=_pick_float(row, ("MaxNs", "Max_Duration_Ns")),
                percentage=_pick_float(row, ("Percentage", "Pct")),
            )
        )
    entries.sort(key=lambda e: e.total_duration_ns, reverse=True)
    return entries


def parse_rocprofv3_kernel_trace_csv(raw_csv: str) -> list[KernelProfileEntry]:
    """Parse ``rocprofv3 --kernel-trace`` ``*_kernel_trace.csv`` dispatch rows."""
    reader = csv.DictReader(io.StringIO(raw_csv.strip()))
    grouped: dict[str, dict[str, Any]] = {}
    for row in reader:
        name = _pick_str(row, ("Kernel_Name", "KernelName", "Name"))
        if not name:
            continue
        start_ns = _pick_float(row, ("Start_Timestamp", "StartTimestamp", "Begin_Timestamp"))
        end_ns = _pick_float(row, ("End_Timestamp", "EndTimestamp"))
        dur_ns = _pick_float(row, ("Duration_Ns", "DurationNs"))
        if dur_ns <= 0.0 and end_ns > start_ns:
            dur_ns = end_ns - start_ns

        lds = _pick_int(
            row,
            ("LDS_Block_Size", "Group_Segment_Size", "Static_LDS_Size", "LDS_Size"),
        )
        scratch = _pick_int(
            row,
            ("Scratch_Size", "Private_Segment_Size", "Spill_Bytes"),
        )
        vgpr = _pick_int(row, ("VGPR_Count", "Arch_VGPR", "Accum_VGPR"))
        sgpr = _pick_int(row, ("SGPR_Count", "SGPR"))
        wg_x = max(1, _pick_int(row, ("Workgroup_Size_X", "WorkgroupSizeX"), 1))
        wg_y = max(1, _pick_int(row, ("Workgroup_Size_Y", "WorkgroupSizeY"), 1))
        wg_z = max(1, _pick_int(row, ("Workgroup_Size_Z", "WorkgroupSizeZ"), 1))
        wg_size = wg_x * wg_y * wg_z if any(
            _pick_str(row, (k,)) for k in ("Workgroup_Size_X", "WorkgroupSizeX")
        ) else _pick_int(row, ("Workgroup_Size", "WorkgroupSize"))

        grid_x = _pick_int(row, ("Grid_Size_X", "GridSizeX"))
        grid_y = max(1, _pick_int(row, ("Grid_Size_Y", "GridSizeY"), 1))
        grid_z = max(1, _pick_int(row, ("Grid_Size_Z", "GridSizeZ"), 1))
        raw_grid = grid_x * grid_y * grid_z if grid_x > 0 else _pick_int(row, ("Grid_Size", "GridSize"))
        # rocprofv3 reports Grid_Size in work-items (threads); divide by workgroup_size when divisible
        grid_wgs = (
            max(1, raw_grid // wg_size)
            if (raw_grid > 0 and wg_size > 0 and raw_grid >= wg_size)
            else raw_grid
        )

        bucket = grouped.setdefault(
            name,
            {
                "calls": 0,
                "durations": [],
                "lds": 0,
                "scratch": 0,
                "vgpr": 0,
                "sgpr": 0,
                "wg_size": 0,
                "grid_wgs": 0,
            },
        )
        bucket["calls"] += 1
        if dur_ns > 0.0:
            bucket["durations"].append(dur_ns)
        bucket["lds"] = max(bucket["lds"], lds)
        bucket["scratch"] = max(bucket["scratch"], scratch)
        bucket["vgpr"] = max(bucket["vgpr"], vgpr)
        bucket["sgpr"] = max(bucket["sgpr"], sgpr)
        bucket["wg_size"] = max(bucket["wg_size"], wg_size)
        bucket["grid_wgs"] = max(bucket["grid_wgs"], grid_wgs)

    grand_total = sum(sum(v["durations"]) for v in grouped.values()) or 1.0
    entries: list[KernelProfileEntry] = []
    for name, info in grouped.items():
        durs: list[float] = info["durations"]
        total_ns = sum(durs)
        avg_ns = total_ns / len(durs) if durs else 0.0
        entries.append(
            KernelProfileEntry(
                name=name,
                calls=info["calls"],
                total_duration_ns=total_ns,
                avg_duration_ns=avg_ns,
                min_duration_ns=min(durs) if durs else 0.0,
                max_duration_ns=max(durs) if durs else 0.0,
                percentage=(total_ns / grand_total) * 100.0 if durs else 0.0,
                lds_bytes=info["lds"],
                scratch_bytes=info["scratch"],
                vgpr_count=info["vgpr"],
                sgpr_count=info["sgpr"],
                workgroup_size=info["wg_size"],
                grid_workgroups=info["grid_wgs"],
            )
        )
    entries.sort(key=lambda e: e.total_duration_ns, reverse=True)
    return entries


def parse_rocprofv3_counter_csv(raw_csv: str) -> dict[str, dict[str, float]]:
    """Parse ``rocprofv3 --pmc`` ``*_counter_collection.csv`` into per-kernel averages.

    Supports both long-form (``Kernel_Name, Counter_Name, Counter_Value``) and
    wide-form (one column per PMC metric) CSV formats emitted across ROCm 6/7.
    """
    reader = csv.DictReader(io.StringIO(raw_csv.strip()))
    if not reader.fieldnames:
        return {}
    norm_fields = {_clean_key(f): f for f in reader.fieldnames}
    is_long_form = "countername" in norm_fields and "countervalue" in norm_fields

    accum: dict[str, dict[str, list[float]]] = {}
    meta_keys = {
        "correlationid",
        "dispatchid",
        "gpuid",
        "queueid",
        "pid",
        "tid",
        "processid",
        "streamid",
        "kind",
        "kernelid",
        "kernelname",
        "name",
        "starttimestamp",
        "endtimestamp",
        "durationns",
        "gridsize",
        "gridsizex",
        "gridsizey",
        "gridsizez",
        "workgroupsize",
        "workgroupsizex",
        "workgroupsizey",
        "workgroupsizez",
        "ldsblocksize",
        "scratchsize",
        "vgprcount",
        "accumvgprcount",
        "sgprcount",
        "agentid",
    }

    for row in reader:
        name = _pick_str(row, ("Kernel_Name", "KernelName", "Name"), "__global__")
        k_bucket = accum.setdefault(name, {})
        if is_long_form:
            c_name = _pick_str(row, ("Counter_Name", "CounterName"))
            if not c_name:
                continue
            val = _pick_float(row, ("Counter_Value", "CounterValue"), float("nan"))
            if math.isfinite(val):
                k_bucket.setdefault(c_name, []).append(val)
        else:
            for col, raw_val in row.items():
                if not col or _clean_key(col) in meta_keys:
                    continue
                if raw_val is None or str(raw_val).strip() == "":
                    continue
                try:
                    val = float(str(raw_val).strip().rstrip("%"))
                except ValueError:
                    continue
                if math.isfinite(val):
                    k_bucket.setdefault(col.strip(), []).append(val)

    return {
        k_name: {c_name: sum(vals) / len(vals) for c_name, vals in c_map.items() if vals}
        for k_name, c_map in accum.items()
    }


def _merge_entries(
    stats: Sequence[KernelProfileEntry],
    traces: Sequence[KernelProfileEntry],
    counters_by_kernel: Mapping[str, Mapping[str, float]],
) -> list[KernelProfileEntry]:
    by_name: dict[str, KernelProfileEntry] = {}
    for entry in stats:
        by_name[entry.name] = entry
    for tr in traces:
        prev = by_name.get(tr.name)
        if prev is None:
            by_name[tr.name] = tr
        else:
            by_name[tr.name] = KernelProfileEntry(
                name=prev.name,
                calls=max(prev.calls, tr.calls),
                total_duration_ns=prev.total_duration_ns or tr.total_duration_ns,
                avg_duration_ns=prev.avg_duration_ns or tr.avg_duration_ns,
                min_duration_ns=prev.min_duration_ns or tr.min_duration_ns,
                max_duration_ns=prev.max_duration_ns or tr.max_duration_ns,
                percentage=prev.percentage or tr.percentage,
                lds_bytes=max(prev.lds_bytes, tr.lds_bytes),
                scratch_bytes=max(prev.scratch_bytes, tr.scratch_bytes),
                vgpr_count=max(prev.vgpr_count, tr.vgpr_count),
                sgpr_count=max(prev.sgpr_count, tr.sgpr_count),
                workgroup_size=max(prev.workgroup_size, tr.workgroup_size),
                grid_workgroups=max(prev.grid_workgroups, tr.grid_workgroups),
                counters=dict(prev.counters),
            )

    merged: list[KernelProfileEntry] = []
    global_counters = counters_by_kernel.get("__global__", {})
    for name, entry in by_name.items():
        c_dict = dict(global_counters)
        c_dict.update(entry.counters)
        if name in counters_by_kernel:
            c_dict.update(counters_by_kernel[name])
        merged.append(
            KernelProfileEntry(
                name=entry.name,
                calls=entry.calls,
                total_duration_ns=entry.total_duration_ns,
                avg_duration_ns=entry.avg_duration_ns,
                min_duration_ns=entry.min_duration_ns,
                max_duration_ns=entry.max_duration_ns,
                percentage=entry.percentage,
                lds_bytes=entry.lds_bytes,
                scratch_bytes=entry.scratch_bytes,
                vgpr_count=entry.vgpr_count,
                sgpr_count=entry.sgpr_count,
                workgroup_size=entry.workgroup_size,
                grid_workgroups=entry.grid_workgroups,
                counters=c_dict,
            )
        )
    # Include kernels that only appeared in counter_collection.csv
    for name, c_map in counters_by_kernel.items():
        if name != "__global__" and name not in by_name:
            merged.append(KernelProfileEntry(name=name, counters=dict(c_map)))

    merged.sort(key=lambda e: e.total_duration_ns, reverse=True)
    return merged


def _lookup_counter(counters: Mapping[str, float], *aliases: str) -> float | None:
    norm = {_clean_key(k): v for k, v in counters.items()}
    for alias in aliases:
        val = norm.get(_clean_key(alias))
        if val is not None:
            return val
    return None


def classify_amd_bottleneck(
    kernels: Sequence[KernelProfileEntry],
    device: DeviceInfo | None = None,
    *,
    source_files: Sequence[str] = (),
) -> RocprofReport:
    """Classify the primary GPU bottleneck and generate actionable Triton/HIP directives."""
    if not kernels:
        return RocprofReport(
            kernels=(),
            primary_kernel=None,
            bottleneck="NO_KERNEL_DATA",
            achieved_bw_gbps=None,
            l2_hit_rate_pct=None,
            lds_utilization_pct=None,
            directives=("No GPU kernel records found in rocprofv3 output.",),
            source_files=tuple(source_files),
        )

    primary = kernels[0]
    c = primary.counters
    lds_limit = device.shared_memory_bytes if (device and device.shared_memory_bytes > 0) else 65536
    cu_count = device.compute_units if (device and device.compute_units > 0) else 64
    wave_size = device.wave_size if (device and device.wave_size > 0) else 64
    arch = device.arch if device else "gfx942"

    lds_util_pct = (primary.lds_bytes / lds_limit) * 100.0 if primary.lds_bytes > 0 else None

    # Compute L2 / TCC hit rate if available
    l2_hit = _lookup_counter(c, "L2CacheHit", "TCC_HIT_RATE")
    if l2_hit is None:
        tcc_hit = _lookup_counter(c, "TCC_HIT_sum", "TCC_HIT")
        tcc_miss = _lookup_counter(c, "TCC_MISS_sum", "TCC_MISS")
        if tcc_hit is not None and tcc_miss is not None and (tcc_hit + tcc_miss) > 0:
            l2_hit = (tcc_hit / (tcc_hit + tcc_miss)) * 100.0

    # Compute effective HBM bandwidth from FETCH_SIZE + WRITE_SIZE (reported in KB by rocprof)
    achieved_bw: float | None = None
    fetch_kb = _lookup_counter(c, "FETCH_SIZE")
    write_kb = _lookup_counter(c, "WRITE_SIZE")
    if (fetch_kb is not None or write_kb is not None) and primary.avg_duration_ns > 0.0:
        total_bytes = ((fetch_kb or 0.0) + (write_kb or 0.0)) * 1024.0
        achieved_bw = total_bytes / primary.avg_duration_ns  # bytes/ns == GB/s

    valu_util = _lookup_counter(c, "VALUUtilization", "VALUBusy")
    mem_busy = _lookup_counter(c, "MemUnitBusy", "MemUnitStalled")
    lds_conflict = _lookup_counter(c, "LDSBankConflict")

    directives: list[str] = []
    bottleneck = "BALANCED"

    if primary.scratch_bytes > 0:
        bottleneck = "REGISTER_SPILL_BOUND"
        directives.append(
            f"CRITICAL register spill ({primary.scratch_bytes} B/thread scratch): "
            "shrink BLOCK_N / BLOCK_M, reduce num_stages to 1-2, or keep intermediate tiles in bf16/fp16."
        )
    elif primary.lds_bytes > lds_limit:
        bottleneck = "LDS_CAPACITY_EXCEEDED"
        directives.append(
            f"LDS usage ({primary.lds_bytes} B) exceeds {arch} {lds_limit} B hardware limit: "
            "reduce tile width or num_stages, or fuse accumulation via tl.dot(..., acc=...)."
        )
    elif lds_conflict is not None and lds_conflict >= 5.0:
        bottleneck = "LDS_BANK_CONFLICT_BOUND"
        directives.append(
            f"High LDS bank conflicts ({lds_conflict:.1f}%): pad shared-memory row stride or swizzle tile loads."
        )
    elif primary.avg_duration_us > 0.0 and primary.avg_duration_us < 15.0:
        bottleneck = "LAUNCH_LATENCY_BOUND"
        directives.append(
            f"Short kernel ({primary.avg_duration_us:.1f} us avg): fuse adjacent pointwise/norm ops into one Triton kernel to amortize HIP launch latency."
        )
    elif (mem_busy is not None and mem_busy >= 65.0) and (valu_util is None or valu_util < 55.0):
        bottleneck = "MEMORY_BANDWIDTH_BOUND"
        directives.append(
            f"Memory-bound (MemUnitBusy={mem_busy:.1f}%, VALU={valu_util if valu_util is not None else 0.0:.1f}%): "
            "increase vectorization width (align contiguous loads to 128-bit), avoid masking on power-of-2 inner dims, and fuse epilogues."
        )
    elif valu_util is not None and valu_util >= 70.0:
        bottleneck = "COMPUTE_BOUND"
        directives.append(
            f"Compute-bound (VALU={valu_util:.1f}%): widen MFMA/WMMA dot tiles (tl.dot with bf16/fp16 inputs) and tune waves_per_eu."
        )
    elif achieved_bw is not None and achieved_bw > 0.0 and (mem_busy is None or mem_busy >= 50.0):
        bottleneck = "MEMORY_BANDWIDTH_BOUND"
        directives.append(
            f"Observed HBM traffic {achieved_bw:.1f} GB/s: coalesce memory transactions and tune BLOCK_N/num_warps for {arch}."
        )

    # Secondary architectural checks
    if primary.vgpr_count >= 128 and bottleneck != "REGISTER_SPILL_BOUND":
        directives.append(
            f"High VGPR pressure ({primary.vgpr_count} VGPRs/thread): cap live fp32 accumulators to improve CU occupancy."
        )
    if lds_util_pct is not None and 50.0 < lds_util_pct <= 100.0:
        directives.append(
            f"LDS uses {primary.lds_bytes} B ({lds_util_pct:.0f}% of {lds_limit} B), capping active workgroups per CU to 1."
        )
    if primary.workgroup_size > 0 and primary.workgroup_size % wave_size != 0:
        directives.append(
            f"Workgroup size {primary.workgroup_size} is not a multiple of {arch} Wave{wave_size}; align num_warps cleanly."
        )
    if primary.grid_workgroups > 0 and primary.grid_workgroups < cu_count:
        directives.append(
            f"Grid under-fills GPU ({primary.grid_workgroups} workgroups < {cu_count} CUs on {arch}): split along batch/head/K or reduce BLOCK_N."
        )
    if l2_hit is not None and l2_hit < 40.0:
        directives.append(
            f"Low L2/TCC cache hit rate ({l2_hit:.1f}%): remap program IDs for XCD/L2 spatial locality (grouped tile order)."
        )
    if device is not None and device.unified_memory:
        directives.append(
            "Unified-memory APU (Strix Halo): keep working set inside MALL/L2 and avoid redundant temporary HBM/LPDDR5X buffers."
        )
    if not directives:
        directives.append(
            f"Sweep BLOCK_N / num_warps (Wave{wave_size}) and verify vectorized 128-bit loads on {arch}."
        )

    return RocprofReport(
        kernels=tuple(kernels),
        primary_kernel=primary,
        bottleneck=bottleneck,
        achieved_bw_gbps=achieved_bw,
        l2_hit_rate_pct=l2_hit,
        lds_utilization_pct=lds_util_pct,
        directives=tuple(directives),
        source_files=tuple(source_files),
    )


def parse_rocprof_directory(
    path: Path,
    device: DeviceInfo | None = None,
) -> RocprofReport:
    """Parse a single ``rocprofv3`` CSV/JSON file or a directory of output files."""
    if not path.exists():
        raise FileNotFoundError(f"rocprofv3 output path not found: {path}")

    files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file())
    stats: list[KernelProfileEntry] = []
    traces: list[KernelProfileEntry] = []
    counters: dict[str, dict[str, float]] = {}
    used_files: list[str] = []

    non_kernel_markers = ("api_stats", "api_trace", "memory_copy", "marker", "hip_stats", "hsa_")
    json_candidates: list[Path] = []

    for fpath in files:
        lname = fpath.name.lower()
        if any(tok in lname for tok in non_kernel_markers):
            continue
        if lname.endswith(".csv"):
            text = fpath.read_text(encoding="utf-8", errors="replace")
            first_line = text.splitlines()[0].lower() if text.splitlines() else ""
            if "kernel_stats" in lname or (
                "totaldurationns" in first_line
                and "calls" in first_line
                and "kernel" in lname
            ):
                stats.extend(parse_rocprofv3_kernel_stats_csv(text))
                used_files.append(str(fpath))
            elif (
                "counter_collection" in lname
                or "counter_name" in first_line
                or "valuutilization" in first_line
                or "fetch_size" in first_line
            ):
                parsed = parse_rocprofv3_counter_csv(text)
                for k_name, c_map in parsed.items():
                    counters.setdefault(k_name, {}).update(c_map)
                # ROCm 7.x counter_collection.csv also carries timing & VGPR/LDS/Scratch columns
                if any(
                    col in first_line
                    for col in ("start_timestamp", "lds_block_size", "scratch_size", "vgpr_count")
                ):
                    traces.extend(parse_rocprofv3_kernel_trace_csv(text))
                used_files.append(str(fpath))
            elif "kernel_trace" in lname or (
                ("kernel_name" in first_line or "lds_block_size" in first_line)
                and "start_timestamp" in first_line
            ):
                traces.extend(parse_rocprofv3_kernel_trace_csv(text))
                used_files.append(str(fpath))
        elif lname.endswith(".json") and "rocprof" in lname and (
            path.is_file() or "summary" not in lname
        ):
            json_candidates.append(fpath)

    if not stats and not traces and not counters:
        for fpath in json_candidates:
            try:
                payload = json.loads(fpath.read_text(encoding="utf-8"))
            except ValueError:
                continue
            if isinstance(payload, dict) and isinstance(payload.get("kernels"), list):
                for item in payload["kernels"]:
                    if isinstance(item, dict) and item.get("name"):
                        stats.append(
                            KernelProfileEntry(
                                name=str(item["name"]),
                                calls=int(item.get("calls", 1)),
                                total_duration_ns=float(item.get("total_duration_ns", 0.0)),
                                avg_duration_ns=float(item.get("avg_duration_ns", 0.0)),
                                lds_bytes=int(item.get("lds_bytes", 0)),
                                scratch_bytes=int(item.get("scratch_bytes", 0)),
                                vgpr_count=int(item.get("vgpr_count", 0)),
                                sgpr_count=int(item.get("sgpr_count", 0)),
                                workgroup_size=int(item.get("workgroup_size", 0)),
                                grid_workgroups=int(item.get("grid_workgroups", 0)),
                                counters={
                                    str(k): float(v)
                                    for k, v in dict(item.get("counters", {})).items()
                                },
                            )
                        )
                used_files.append(str(fpath))

    merged = _merge_entries(stats, traces, counters)
    return classify_amd_bottleneck(merged, device=device, source_files=used_files)


def format_profiler_feedback(report: RocprofReport) -> str:
    """Format a compact LLM-injectable hardware profiling feedback block."""
    if report.primary_kernel is None:
        return "rocprofv3 summary: no kernel records parsed."
    pk = report.primary_kernel
    lines = [
        f"rocprofv3 primary kernel: `{pk.name}`",
        f"- Bottleneck class: **{report.bottleneck}**",
        f"- Timing: avg={pk.avg_duration_us:.2f} us, calls={pk.calls}, share={pk.percentage:.1f}%",
    ]
    res_parts: list[str] = []
    if pk.vgpr_count:
        res_parts.append(f"VGPR={pk.vgpr_count}")
    if pk.sgpr_count:
        res_parts.append(f"SGPR={pk.sgpr_count}")
    if pk.lds_bytes:
        lds_s = f"LDS={pk.lds_bytes}B"
        if report.lds_utilization_pct is not None:
            lds_s += f" ({report.lds_utilization_pct:.0f}%)"
        res_parts.append(lds_s)
    if pk.scratch_bytes:
        res_parts.append(f"SCRATCH={pk.scratch_bytes}B")
    if pk.workgroup_size:
        res_parts.append(f"WG={pk.workgroup_size}")
    if pk.grid_workgroups:
        res_parts.append(f"GridWGs={pk.grid_workgroups}")
    if res_parts:
        lines.append("- Resources: " + ", ".join(res_parts))

    metric_parts: list[str] = []
    if report.achieved_bw_gbps is not None:
        metric_parts.append(f"HBM_BW={report.achieved_bw_gbps:.1f} GB/s")
    if report.l2_hit_rate_pct is not None:
        metric_parts.append(f"L2_Hit={report.l2_hit_rate_pct:.1f}%")
    if metric_parts:
        lines.append("- Counters: " + ", ".join(metric_parts))

    if report.directives:
        lines.append("- Actionable directives:")
        for d in report.directives:
            lines.append(f"  * {d}")
    return "\n".join(lines)


def format_judge_shape_feedback(report: JudgeReport) -> str:
    """Summarize per-shape judge timings so the next LLM generation targets lagging shapes."""
    if not report.results:
        return ""
    lines = [
        f"Latest isolated judge per-shape profile ({report.op_name}, geomean={report.geomean_vs_baseline:.2f}x):"
    ]
    lagging = [r for r in report.results if r.passed and r.speedup_vs_baseline < 1.0]
    for r in report.results:
        status = "PASS" if r.passed else f"FAIL({r.failure_reason[:60]})"
        rel_s = f"{r.rel_l2_err:.2e}" if r.rel_l2_err is not None else "n/a"
        lines.append(
            f"- {r.shape_label}: {status} | cand={r.candidate_us:.1f}us vs base={r.baseline_us:.1f}us "
            f"({r.speedup_vs_baseline:.2f}x) | rel_l2={rel_s}"
        )
    if lagging:
        worst = min(lagging, key=lambda r: r.speedup_vs_baseline)
        lines.append(
            f"- Priority target: `{worst.shape_label}` is currently lagging baseline at "
            f"{worst.speedup_vs_baseline:.2f}x ({worst.candidate_us:.1f}us vs {worst.baseline_us:.1f}us); "
            "optimize tiling, vectorization, or non-power-of-2 tail masking for this shape without regressing others."
        )
    return "\n".join(lines)
