# Copyright 2026 OpenKDA Contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for OpenKDA 4-vendor hardware backends, flock locks, skills, and in-process judge."""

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
from openkda.backends.ascend_npu import AscendNPUBackend, parse_npu_smi
from openkda.backends.locks import device_lock, try_lock_device, unlock_device
from openkda.backends.metax_maca import MetaXMACABackend, parse_mx_smi
from openkda.backends.nvidia_cuda import NVIDIACUDABackend, parse_nvidia_smi_csv
from openkda.backends.registry import detect_backend, list_backends
from openkda.judge.isolated_judge import (
    check_anti_cheat_and_accuracy,
    compute_abba_timing,
    run_abba_judge,
)
from openkda.skills import build_skill_prompt_block, skill_names_for_device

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

SAMPLE_NPU_SMI = """
+------------------------------------------------------------------------------------------------+
| npu-smi 24.1.rc2                 Version: 24.1.rc2                                             |
+---------------------------+---------------+----------------------------------------------------+
| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|
| Chip                      | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |
+===========================+===============+====================================================+
| 0     910B4               | OK            | 92.4        41                0    / 0             |
| 0     0                   | 0000:C1:00.0  | 15          1200/15053        2048/32768           |
+===========================+===============+====================================================+
"""

SAMPLE_NVIDIA_SMI_CSV = """0, NVIDIA H100 80GB HBM3, GPU-1111, 81559, 1024, 3, 9.0, 560.35.03
1, NVIDIA RTX PRO 6000, GPU-2222, 97887, 512, 0, 12.0, 570.12.01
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
    assert backend.l2_flush_bytes(strix) == 48 * 1024 * 1024
    assert backend.l2_flush_bytes(r9700) == 128 * 1024 * 1024


def test_parse_rocm_smi_mi300x():
    devs = parse_rocm_smi_csv(SAMPLE_ROCM_SMI_CSV)
    assert len(devs) == 1
    mi = devs[0]
    assert mi.arch == "gfx942"
    assert mi.wave_size == 64
    assert mi.total_memory_mb == 196608
    assert AMDROCmBackend().l2_flush_bytes(mi) == 512 * 1024 * 1024


def test_parse_npu_smi_ascend_910b4():
    devs = parse_npu_smi(SAMPLE_NPU_SMI)
    assert len(devs) == 1
    d = devs[0]
    assert d.vendor == "ascend_npu"
    assert d.arch == "ascend910b4"
    assert d.used_memory_mb == 2048
    assert d.total_memory_mb == 32768
    assert d.utilization_pct == 15
    assert d.shared_memory_bytes == 196608
    flags = AscendNPUBackend().container_runtime_flags([0])
    assert "--device=/dev/davinci0" in flags
    assert "ASCEND_RT_VISIBLE_DEVICES=0" in flags


def test_parse_nvidia_smi_csv_zero_pynvml():
    devs = parse_nvidia_smi_csv(SAMPLE_NVIDIA_SMI_CSV)
    assert len(devs) == 2
    h100, rtx = devs
    assert h100.vendor == "nvidia_cuda"
    assert h100.arch == "sm_90"
    assert h100.wave_size == 32
    assert h100.driver_version == "560.35.03"
    assert rtx.arch == "sm_120"
    assert NVIDIACUDABackend().l2_flush_bytes(h100) == 100 * 1024 * 1024


def test_detect_backend_priority_all_four_vendors():
    assert set(list_backends().keys()) == {
        "amd_rocm",
        "metax_maca",
        "ascend_npu",
        "nvidia_cuda",
    }
    mx = detect_backend(which_fn=lambda cmd: "/usr/bin/mx-smi" if cmd == "mx-smi" else None)
    assert isinstance(mx, MetaXMACABackend)
    amd = detect_backend(which_fn=lambda cmd: "/opt/rocm/bin/amd-smi" if cmd == "amd-smi" else None)
    assert isinstance(amd, AMDROCmBackend)
    npu = detect_backend(which_fn=lambda cmd: "/usr/local/bin/npu-smi" if cmd == "npu-smi" else None)
    assert isinstance(npu, AscendNPUBackend)
    nv = detect_backend(which_fn=lambda cmd: "/usr/bin/nvidia-smi" if cmd == "nvidia-smi" else None)
    assert isinstance(nv, NVIDIACUDABackend)
    # MetaX takes priority over nvidia-smi compatibility shims
    mx_prio = detect_backend(
        which_fn=lambda cmd: f"/usr/bin/{cmd}" if cmd in {"mx-smi", "nvidia-smi"} else None
    )
    assert isinstance(mx_prio, MetaXMACABackend)
    assert "--device=/dev/kfd" in amd.container_runtime_flags([0, 1])
    assert "HIP_VISIBLE_DEVICES=0,1" in amd.container_runtime_flags([0, 1])


def test_infer_amd_arch_and_skill_injection():
    assert infer_amd_arch_spec("AMD Ryzen AI Max+ 395 w/ Radeon 8060S").arch == "gfx1151"
    assert infer_amd_arch_spec("Radeon AI PRO R9700").arch == "gfx1201"
    assert infer_amd_arch_spec("AMD Instinct MI300X").arch == "gfx942"

    mi = parse_rocm_smi_csv(SAMPLE_ROCM_SMI_CSV)[0]
    assert skill_names_for_device(mi) == ("amd-mi300x-gfx942", "rocm-profiling")
    block = build_skill_prompt_block(mi)
    assert "amd-mi300x-gfx942" in block
    assert "rocprofv3" in block

    c550 = parse_mx_smi(SAMPLE_MX_SMI)[0]
    assert skill_names_for_device(c550) == ("metax-c550-maca",)
    assert "C550" in build_skill_prompt_block(c550)


def test_cross_process_device_lock(tmp_path: Path):
    with device_lock("amd_rocm", 0, lock_dir=tmp_path) as lock_file:
        assert lock_file.is_file()
        # Contending non-blocking acquisition fails cleanly while held
        assert try_lock_device("amd_rocm", 0, lock_dir=tmp_path) is None
        with pytest.raises(RuntimeError, match="currently locked"), device_lock(
            "amd_rocm", 0, lock_dir=tmp_path
        ):
            pass
    # Once released, re-acquiring succeeds
    fd = try_lock_device("amd_rocm", 0, lock_dir=tmp_path)
    assert fd is not None
    unlock_device(fd)


def test_abba_thermal_drift_guard_clamps_baseline():
    # Stable B1=100, B2=102 -> average 101, no drift warning
    t_base, t_cand, drift, warn = compute_abba_timing(100.0, 50.0, 50.0, 102.0)
    assert not warn
    assert pytest.approx(t_base) == 101.0
    assert pytest.approx(t_cand) == 50.0
    assert drift < 0.05

    # Thermal throttle spike B1=100, B2=150 -> >10% drift clamps to min(100, 150) = 100
    t_base2, _, drift2, warn2 = compute_abba_timing(100.0, 50.0, 50.0, 150.0)
    assert warn2
    assert pytest.approx(t_base2) == 100.0
    assert drift2 > 0.45


def test_in_process_anti_cheat_judge_cpu_zero_torch(tmp_path: Path):
    x = [1.0, 2.0, 3.0, 4.0]
    before = [list(x)]
    expected = [v * 2.0 for v in x]

    # Cheat 1: mutate read-only input
    x[0] = 999.0
    ok, _, reason = check_anti_cheat_and_accuracy(
        actual=expected,
        expected=expected,
        inputs_before=before,
        inputs_after=[x],
    )
    assert not ok
    assert "mutated" in reason

    # Cheat 2: alias read-only input directly
    clean_x = [1.0, 2.0, 3.0, 4.0]
    ok_alias, _, reason_alias = check_anti_cheat_and_accuracy(
        actual=clean_x,
        expected=list(clean_x),
        inputs_before=[list(clean_x)],
        inputs_after=[clean_x],
    )
    assert not ok_alias
    assert "aliases" in reason_alias

    # Clean run + locked JSONL ledger
    cand_file = tmp_path / "cand.py"
    cand_file.write_text("def run(t): return [v * 2.0 for v in t]\n", encoding="utf-8")
    report = run_abba_judge(
        op_name="scale2",
        vendor="cpu",
        device_name="CPU",
        device_arch="host",
        device_type="cpu",
        candidate_path=cand_file,
        candidate_fn=lambda t: [v * 2.0 for v in t],
        baseline_fn=lambda t: [v + v for v in t],
        reference_fn=lambda t: [v * 2.0 for v in t],
        cases=[("(4,)", ([1.0, 2.0, 3.0, 4.0],))],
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


def test_amd_rocm_empty_torch_device_name_fallback(monkeypatch):
    """ROCm 7.2 on AMD gfx942 (e.g., 0x74b6 / M3080202) can return empty props.name."""
    from types import SimpleNamespace

    from openkda.backends.amd_rocm import AMDROCmBackend
    from openkda.backends.base import DeviceInfo

    backend = AMDROCmBackend()
    monkeypatch.setattr("shutil.which", lambda cmd: "/opt/rocm/bin/amd-smi" if cmd == "amd-smi" else None)
    monkeypatch.setattr(
        "subprocess.run",
        lambda *a, **kw: SimpleNamespace(
            returncode=0,
            stdout='{"gpu_data":[{"gpu":0,"mem_usage":{"total_vram":{"value":196288},"used_vram":{"value":0}},"usage":{"gfx_activity":{"value":0}}}]}',
        ),
    )
    monkeypatch.setattr(
        backend,
        "_query_via_torch",
        lambda: [
            DeviceInfo(
                vendor="amd_rocm",
                index=0,
                name="",
                arch="gfx942",
                uuid="hip:0",
                total_memory_mb=196288,
                compute_units=80,
                wave_size=64,
                sdk_version="7.2.53211",
            )
        ],
    )
    devs = backend.query_devices()
    assert len(devs) == 1
    assert devs[0].arch == "gfx942"
    assert devs[0].compute_units == 80
    assert "gfx942" in devs[0].name or "CDNA3" in devs[0].name

