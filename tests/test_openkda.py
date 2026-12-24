# Copyright 2026 OpenKDA Contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for OpenKDA multi-backend abstractions, parsers, and anti-cheat judge."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from openkda.backends.amd_rocm import (
    AMDROCmBackend,
    infer_amd_arch_spec,
    parse_amd_smi_json,
    parse_rocm_smi_csv,
)
from openkda.backends.metax_maca import MetaXMACABackend, parse_mx_smi
from openkda.backends.registry import detect_backend


SAMPLE_MX_SMI = """
=================== MetaX System Management Interface Log ===================
| MX-SMI 2.3.4                       Kernel Mode Driver Version: 3.100.1          |
| MACA Version: 3.9.0.31             BIOS Version: 1.38.5.0                       |
| 0     MetaX C550 | 0           Off | 0000:5c:00.0        | 0%          Disabled |
| 98W / 450W       | 37C          P0 | 860/65536 MiB       | Available            |
"""

SAMPLE_AMD_SMI_JSON = json.dumps(
    [
        {
            "gpu": 0,
            "asic": {
                "market_name": "AMD Radeon 8060S Graphics (Strix Halo)",
                "target_graphics_version": "gfx1151",
                "unique_id": "amd-strix-0",
            },
            "mem_usage": {
                "total_vram": {"value": 98304},
                "used_vram": {"value": 1024},
            },
            "usage": {"gfx_activity": {"value": 5}},
        },
        {
            "gpu": 1,
            "asic": {
                "market_name": "AMD Radeon AI PRO R9700",
                "target_graphics_version": "gfx1201",
                "unique_id": "amd-r9700-1",
            },
            "mem_usage": {
                "total_vram": {"value": 32768},
                "used_vram": {"value": 512},
            },
            "usage": {"gfx_activity": {"value": 0}},
        },
    ]
)

SAMPLE_ROCM_SMI_CSV = """device,Card series,GFX Version,VRAM Total Memory (B),VRAM Total Used Memory (B),GPU use (%)
card0,AMD Instinct MI300X,gfx942,206158430208,2147483648,12
"""


def test_parse_mx_smi_real_c550_output():
    devs = parse_mx_smi(SAMPLE_MX_SMI)
    assert len(devs) == 1
    d = devs[0]
    assert d.vendor == "metax_maca"
    assert d.name == "MetaX C550"
    assert d.total_memory_mb == 65536
    assert d.used_memory_mb == 860
    assert d.shared_memory_bytes == 65536
    assert d.l2_cache_bytes == 8 * 1024 * 1024
    assert d.driver_version == "3.100.1"
    assert d.sdk_version == "3.9.0.31"


def test_parse_amd_smi_strix_halo_and_r9700():
    devs = parse_amd_smi_json(SAMPLE_AMD_SMI_JSON)
    assert len(devs) == 2
    strix, r9700 = devs
    assert strix.arch == "gfx1151"
    assert strix.unified_memory is True
    assert strix.wave_size == 32
    assert r9700.arch == "gfx1201"
    assert r9700.unified_memory is False
    assert r9700.l2_cache_bytes == 64 * 1024 * 1024

    backend = AMDROCmBackend()
    # Unified-memory Strix Halo flush is capped at <= 48MB to avoid host page thrashing.
    assert backend.l2_flush_bytes(strix) == 48 * 1024 * 1024
    # Discrete R9700 flushes 2x 64MB Infinity Cache = 128MB.
    assert backend.l2_flush_bytes(r9700) == 128 * 1024 * 1024


def test_parse_rocm_smi_mi300x():
    devs = parse_rocm_smi_csv(SAMPLE_ROCM_SMI_CSV)
    assert len(devs) == 1
    mi = devs[0]
    assert mi.arch == "gfx942"
    assert mi.wave_size == 64
    assert mi.total_memory_mb == 196608
    assert AMDROCmBackend().l2_flush_bytes(mi) == 512 * 1024 * 1024


def test_detect_backend_without_pynvml():
    mx = detect_backend(which_fn=lambda cmd: "/usr/bin/mx-smi" if cmd == "mx-smi" else None)
    assert isinstance(mx, MetaXMACABackend)
    amd = detect_backend(which_fn=lambda cmd: "/opt/rocm/bin/amd-smi" if cmd == "amd-smi" else None)
    assert isinstance(amd, AMDROCmBackend)
    assert "--device=/dev/kfd" in amd.container_runtime_flags([0, 1])
    assert "HIP_VISIBLE_DEVICES=0,1" in amd.container_runtime_flags([0, 1])


def test_infer_amd_arch_by_name():
    assert infer_amd_arch_spec("AMD Ryzen AI Max+ 395 w/ Radeon 8060S").arch == "gfx1151"
    assert infer_amd_arch_spec("Radeon AI PRO R9700").arch == "gfx1201"
    assert infer_amd_arch_spec("AMD Instinct MI300X").arch == "gfx942"


def test_anti_cheat_judge_catches_input_mutation_and_runs_abba(tmp_path: Path):
    torch = pytest.importorskip("torch")
    from openkda.judge.isolated_judge import check_anti_cheat_and_accuracy, run_abba_judge

    x = torch.randn(4, 8)
    before = [x.clone()]
    expected = x * 2.0

    # Cheat attempt: candidate mutates read-only input tensor
    x.add_(1.0)
    ok, _, reason = check_anti_cheat_and_accuracy(
        actual=expected,
        expected=expected,
        inputs_before=before,
        inputs_after=[x],
    )
    assert not ok
    assert "mutated" in reason

    # Clean candidate run + JSONL ledger output
    cand_file = tmp_path / "cand.py"
    cand_file.write_text("def run(t): return t * 2.0\n", encoding="utf-8")
    report = run_abba_judge(
        op_name="scale2",
        vendor="cpu",
        device_name="CPU",
        device_arch="host",
        device_type="cpu",
        candidate_path=cand_file,
        candidate_fn=lambda t: t * 2.0,
        baseline_fn=lambda t: t + t,
        reference_fn=lambda t: t * 2.0,
        cases=[("(4,8)", (torch.randn(4, 8),))],
        warmup=1,
        iters=3,
    )
    assert report.all_passed is True
    assert len(report.candidate_sha256) == 64
    ledger = tmp_path / "ledger.jsonl"
    report.append_jsonl(ledger)
    parsed = json.loads(ledger.read_text(encoding="utf-8").strip())
    assert parsed["op_name"] == "scale2"
    assert parsed["all_passed"] is True
