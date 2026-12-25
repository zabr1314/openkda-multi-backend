# Copyright 2026 OpenKDA Contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for rocprofv3 parser, bottleneck advisor, SGLang/KDA task specs, and HTML reports."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from openkda.agent.evolver import EvolutionaryKernelAgent
from openkda.agent.llm_client import ProposalContext, ScriptedProposer
from openkda.backends.base import DeviceInfo, LanguageProfile
from openkda.cli import main as cli_main
from openkda.judge.isolated_judge import JudgeReport, ShapeResult
from openkda.judge.static_gate import check_source
from openkda.profilers.rocprof import (
    classify_amd_bottleneck,
    format_judge_shape_feedback,
    format_profiler_feedback,
    parse_rocprof_directory,
    parse_rocprofv3_counter_csv,
    parse_rocprofv3_kernel_stats_csv,
    parse_rocprofv3_kernel_trace_csv,
)
from openkda.reporting import format_ledger_html, format_ledger_markdown, load_jsonl

REPO_ROOT = Path(__file__).resolve().parents[1]

SAMPLE_KERNEL_STATS_CSV = """Name,Calls,TotalDurationNs,AverageNs,Percentage,MinNs,MaxNs,StdDev
_kda_l2norm_rocm_kernel,20,2824000,141200,88.4,138000,146000,2100
_memset_flush,20,370000,18500,11.6,18000,19200,300
"""

SAMPLE_KERNEL_TRACE_CSV = """Kernel_Name,Start_Timestamp,End_Timestamp,LDS_Block_Size,Scratch_Size,VGPR_Count,SGPR_Count,Workgroup_Size_X,Workgroup_Size_Y,Workgroup_Size_Z,Grid_Size_X,Grid_Size_Y,Grid_Size_Z
_kda_l2norm_rocm_kernel,1000000,1141200,4096,0,64,32,256,1,1,131072,1,1
_kda_l2norm_rocm_kernel,2000000,2141200,4096,0,64,32,256,1,1,131072,1,1
"""

SAMPLE_COUNTER_LONG_CSV = """Kernel_Name,Counter_Name,Counter_Value
_kda_l2norm_rocm_kernel,FETCH_SIZE,131072
_kda_l2norm_rocm_kernel,WRITE_SIZE,131072
_kda_l2norm_rocm_kernel,TCC_HIT,8000
_kda_l2norm_rocm_kernel,TCC_MISS,2000
_kda_l2norm_rocm_kernel,MemUnitBusy,84.5
_kda_l2norm_rocm_kernel,VALUUtilization,22.0
"""

SAMPLE_SPILL_TRACE_CSV = """Kernel_Name,Start_Timestamp,End_Timestamp,LDS_Block_Size,Scratch_Size,VGPR_Count,SGPR_Count,Workgroup_Size_X,Grid_Size_X
_bad_spill_kernel,0,500000,49152,512,160,64,192,4096
"""


def _gfx942_device() -> DeviceInfo:
    return DeviceInfo(
        vendor="amd_rocm",
        index=0,
        name="AMD CDNA3 (Instinct MI300X / MI308X)",
        arch="gfx942",
        total_memory_mb=196288,
        compute_units=80,
        shared_memory_bytes=65536,
        l2_cache_bytes=256 * 1024 * 1024,
        wave_size=64,
    )


def test_parse_rocprofv3_directory_and_memory_bound_diagnosis(tmp_path: Path):
    (tmp_path / "run_kernel_stats.csv").write_text(SAMPLE_KERNEL_STATS_CSV, encoding="utf-8")
    (tmp_path / "run_kernel_trace.csv").write_text(SAMPLE_KERNEL_TRACE_CSV, encoding="utf-8")
    (tmp_path / "run_counter_collection.csv").write_text(SAMPLE_COUNTER_LONG_CSV, encoding="utf-8")

    stats = parse_rocprofv3_kernel_stats_csv(SAMPLE_KERNEL_STATS_CSV)
    assert len(stats) == 2
    assert stats[0].name == "_kda_l2norm_rocm_kernel"
    assert abs(stats[0].avg_duration_us - 141.2) < 1e-6

    traces = parse_rocprofv3_kernel_trace_csv(SAMPLE_KERNEL_TRACE_CSV)
    assert traces[0].lds_bytes == 4096
    assert traces[0].vgpr_count == 64
    assert traces[0].workgroup_size == 256
    assert traces[0].grid_workgroups == 512

    counters = parse_rocprofv3_counter_csv(SAMPLE_COUNTER_LONG_CSV)
    assert counters["_kda_l2norm_rocm_kernel"]["MemUnitBusy"] == 84.5

    report = parse_rocprof_directory(tmp_path, device=_gfx942_device())
    assert report.primary_kernel is not None
    assert report.primary_kernel.name == "_kda_l2norm_rocm_kernel"
    assert report.bottleneck == "MEMORY_BANDWIDTH_BOUND"
    assert report.l2_hit_rate_pct is not None and abs(report.l2_hit_rate_pct - 80.0) < 1e-6
    assert report.achieved_bw_gbps is not None and report.achieved_bw_gbps > 1500.0
    fb = format_profiler_feedback(report)
    assert "MEMORY_BANDWIDTH_BOUND" in fb
    assert "VGPR=64" in fb
    assert "HBM_BW=" in fb


def test_classify_register_spill_and_underfilled_grid():
    traces = parse_rocprofv3_kernel_trace_csv(SAMPLE_SPILL_TRACE_CSV)
    report = classify_amd_bottleneck(traces, device=_gfx942_device())
    assert report.bottleneck == "REGISTER_SPILL_BOUND"
    joined = "\n".join(report.directives)
    assert "register spill" in joined.lower()
    assert "512 B/thread" in joined
    assert "LDS uses 49152 B" in joined
    assert "Grid under-fills GPU" in joined


def test_parse_wide_form_counter_csv():
    wide = "Kernel_Name,VALUUtilization,MemUnitBusy,L2CacheHit\n_my_gemm,82.0,30.0,91.5\n"
    parsed = parse_rocprofv3_counter_csv(wide)
    assert parsed["_my_gemm"]["VALUUtilization"] == 82.0
    assert parsed["_my_gemm"]["L2CacheHit"] == 91.5


def test_all_example_triton_kernels_pass_stage0_pure_triton_gate():
    task_dir = REPO_ROOT / "examples/tasks"
    kernels = [
        task_dir / "kda_l2norm_seed.py",
        task_dir / "kda_l2norm_evolved.py",
        task_dir / "fused_kda_gate_seed.py",
        task_dir / "fused_rmsnorm_gated_seed.py",
    ]
    for kpath in kernels:
        res = check_source(kpath.read_text(encoding="utf-8"), policy="pure_triton", entrypoint="run")
        assert res.passed, f"{kpath.name} failed Stage 0 static gate: {res.violations}"
        assert res.has_kernel_decorator is True
        assert res.violations == ()


def test_new_sglang_kda_task_specs_valid_ast_and_exports():
    for spec_name in (
        "kda_l2norm_spec.py",
        "fused_kda_gate_spec.py",
        "fused_rmsnorm_gated_spec.py",
    ):
        src = (REPO_ROOT / "examples/tasks" / spec_name).read_text(encoding="utf-8")
        for sym in ("OP_NAME", "SHAPES", "def make_inputs", "def reference_fn", "def baseline_fn"):
            assert sym in src, f"{spec_name} missing {sym}"


def test_format_judge_shape_feedback_highlights_lagging_shape():
    rep = JudgeReport(
        op_name="kda_l2norm_fwd",
        vendor="amd_rocm",
        device_name="AMD gfx942",
        device_arch="gfx942",
        candidate_path="seed.py",
        candidate_sha256="a" * 64,
        l2_flush_bytes=512 * 1024 * 1024,
        warmup_iters=6,
        bench_iters=15,
        all_passed=True,
        geomean_vs_baseline=1.09,
        geomean_vs_reference=7.07,
        results=[
            ShapeResult(
                shape_label="T=65536_H=32_D=128_bf16",
                passed=True,
                max_abs_err=1e-3,
                baseline_us=591.2,
                candidate_us=472.9,
                speedup_vs_baseline=1.25,
                rel_l2_err=1.1e-5,
            ),
            ShapeResult(
                shape_label="T=16384_H=16_D=96_bf16",
                passed=True,
                max_abs_err=1e-3,
                baseline_us=66.2,
                candidate_us=72.4,
                speedup_vs_baseline=0.91,
                rel_l2_err=1.2e-5,
            ),
        ],
    )
    fb = format_judge_shape_feedback(rep)
    assert "Priority target: `T=16384_H=16_D=96_bf16`" in fb
    assert "0.91x" in fb


def test_evolver_injects_per_shape_feedback_into_next_prompt(tmp_path: Path):
    spec = tmp_path / "spec.py"
    spec.write_text(
        """
OP_NAME = "vec_scale"
ATOL = 1e-5
RTOL = 1e-5
SHAPES = (("N=8", {"n": 8}),)
def make_inputs(cfg, seed, device):
    return ([float(i + 1 + seed) for i in range(cfg["n"])],)
def reference_fn(x):
    return [v * 2.0 for v in x]
def baseline_fn(x):
    return [v + v for v in x]
""",
        encoding="utf-8",
    )
    seed = tmp_path / "seed.py"
    seed.write_text("def run(x):\n    return [v * 2.0 for v in x]\n", encoding="utf-8")

    seen_feedback: list[str] = []

    class CapturingProposer(ScriptedProposer):
        def propose(self, ctx: ProposalContext):
            seen_feedback.append(ctx.profiler_feedback)
            return super().propose(ctx)

    agent = EvolutionaryKernelAgent(
        proposer=CapturingProposer([("gen1", "def run(x):\n    return [v * 2.0 for v in x]\n")]),
        device=DeviceInfo(vendor="cpu", index=0, name="CPU", arch="host"),
        language=LanguageProfile(
            name="python_cpu",
            title="CPU",
            vendor="cpu",
            compiler="cpython",
            authoring_scope="CPU test",
            language_rule="pure python",
        ),
        device_type="cpu",
        policy="permissive",
        seeds=(0,),
        warmup=1,
        iters=2,
        profiler_feedback="rocprofv3 primary kernel: `_kda_l2norm`",
    )
    summary = agent.run(
        spec_path=spec,
        seed_kernel_path=seed,
        out_dir=tmp_path / "evo_out",
        max_generations=1,
    )
    assert summary.valid_candidates == 2
    assert len(seen_feedback) == 1
    assert "rocprofv3 primary kernel" in seen_feedback[0]
    assert "Latest isolated judge per-shape profile" in seen_feedback[0]


def test_html_dashboard_and_cli_profile_and_multi_ledger_report(tmp_path: Path, capsys):
    amd_ledger = REPO_ROOT / "evidence/amd_mi300x_ledger.jsonl"
    metax_ledger = REPO_ROOT / "evidence/metax_c550_ledger.jsonl"
    entries = load_jsonl(amd_ledger) + load_jsonl(metax_ledger)

    md = format_ledger_markdown(entries)
    assert "kda_l2norm_fwd" in md
    assert "extend_attention" in md

    # XSS escape test via crafted trajectory rationale + real rocprof directory
    prof_dir = tmp_path / "prof"
    prof_dir.mkdir()
    (prof_dir / "run_kernel_stats.csv").write_text(SAMPLE_KERNEL_STATS_CSV, encoding="utf-8")
    (prof_dir / "run_kernel_trace.csv").write_text(SAMPLE_KERNEL_TRACE_CSV, encoding="utf-8")
    (prof_dir / "run_counter_collection.csv").write_text(SAMPLE_COUNTER_LONG_CSV, encoding="utf-8")

    traj_path = tmp_path / "trajectory.jsonl"
    traj_rows = [
        {
            "generation": 0,
            "geomean_vs_baseline": 1.09,
            "static_gate_passed": True,
            "all_passed": True,
            "promoted": True,
            "rationale": "seed <script>alert(1)</script>",
        },
        {
            "generation": 1,
            "geomean_vs_baseline": 0.0,
            "static_gate_passed": False,
            "all_passed": False,
            "promoted": False,
            "rationale": "blocked shortcut",
        },
        {
            "generation": 2,
            "geomean_vs_baseline": 1.24,
            "static_gate_passed": True,
            "all_passed": True,
            "promoted": True,
            "rationale": "D=96 split + autotune",
        },
    ]
    traj_path.write_text("\n".join(json.dumps(r) for r in traj_rows) + "\n", encoding="utf-8")

    html_out = tmp_path / "dashboard.html"
    rc_rep = cli_main(
        [
            "report",
            "--ledger",
            str(amd_ledger),
            "--ledger",
            str(metax_ledger),
            "--trajectory",
            str(traj_path),
            "--rocprof",
            str(prof_dir),
            "--format",
            "html",
            "--out",
            str(html_out),
        ]
    )
    assert rc_rep == 0
    doc = html_out.read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in doc
    assert "kda_l2norm_fwd" in doc
    assert "extend_attention" in doc
    assert "MEMORY_BANDWIDTH_BOUND" in doc
    assert "Autonomous Evolution Trajectory (3 Generations)" in doc
    assert "<script>alert(1)</script>" not in doc
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in doc

    # CLI profile subcommand
    rc_prof = cli_main(["profile", "--input", str(prof_dir), "--backend", "cpu", "--json"])
    assert rc_prof == 0
    captured = capsys.readouterr().out
    parsed_prof = json.loads(captured)
    assert parsed_prof["bottleneck"] == "MEMORY_BANDWIDTH_BOUND"
    assert parsed_prof["primary_kernel"]["name"] == "_kda_l2norm_rocm_kernel"

    # Verify direct format_ledger_html helper with empty entries doesn't crash
    empty_html = format_ledger_html([])
    assert "0 / 0 (0%)" in empty_html
    assert sys.version_info >= (3, 10)


def test_none_and_nonfinite_metrics_do_not_crash_feedback_or_html():
    rep = JudgeReport(
        op_name="kda_l2norm_fwd",
        vendor="amd_rocm",
        device_name="AMD gfx942",
        device_arch="gfx942",
        candidate_path="cheat.py",
        candidate_sha256="b" * 64,
        l2_flush_bytes=0,
        warmup_iters=1,
        bench_iters=1,
        all_passed=False,
        geomean_vs_baseline=0.0,
        geomean_vs_reference=None,
        results=[
            ShapeResult(
                shape_label="T=128_H=32_D=128_bf16",
                passed=False,
                max_abs_err=None,
                baseline_us=10.0,
                candidate_us=0.0,
                speedup_vs_baseline=0.0,
                rel_l2_err=None,
                failure_reason="anti-cheat: input mutated",
            )
        ],
    )
    fb = format_judge_shape_feedback(rep)
    assert "rel_l2=n/a" in fb

    doc = format_ledger_html(
        [
            {
                "op_name": "kda_l2norm_fwd",
                "vendor": "amd_rocm",
                "device_name": "MI308X",
                "device_arch": "gfx942",
                "all_passed": False,
                "geomean_vs_baseline": None,
                "geomean_vs_reference": None,
                "results": [
                    {
                        "shape_label": "S0",
                        "passed": False,
                        "baseline_us": 10.0,
                        "candidate_us": 0.0,
                        "speedup_vs_baseline": -1.0,
                        "rel_l2_err": None,
                        "baseline_drift_pct": None,
                    }
                ],
            }
        ],
        trajectories=[
            {
                "generation": 0,
                "geomean_vs_baseline": float("inf"),
                "static_gate_passed": True,
                "all_passed": True,
                "promoted": True,
                "rationale": "inf guard",
            }
        ],
    )
    assert "cy=\"nan\"" not in doc
    assert "width:-" not in doc
    assert ">n/a<" in doc


def test_rocprof_ignores_hip_api_stats_and_parses_pmc_only_trace(tmp_path: Path):
    hip_api_csv = (
        "Name,Calls,TotalDurationNs,AverageNs,Percentage\n"
        "hipStreamSynchronize,50,99999999,1999999,99.0\n"
    )
    (tmp_path / "run_hip_api_stats.csv").write_text(hip_api_csv, encoding="utf-8")
    (tmp_path / "run_kernel_stats.csv").write_text(SAMPLE_KERNEL_STATS_CSV, encoding="utf-8")
    rep = parse_rocprof_directory(tmp_path, device=_gfx942_device())
    assert rep.primary_kernel is not None
    assert rep.primary_kernel.name == "_kda_l2norm_rocm_kernel"

    pmc_dir = tmp_path / "pmc_only"
    pmc_dir.mkdir()
    pmc_only_csv = (
        "Kernel_Name,Start_Timestamp,End_Timestamp,LDS_Block_Size,Scratch_Size,VGPR_Count,Counter_Name,Counter_Value\n"
        "_my_k,1000,101000,8192,256,128,FETCH_SIZE,1024\n"
        "_my_k,1000,101000,8192,256,128,MemUnitBusy,8.0\n"
    )
    (pmc_dir / "out_counter_collection.csv").write_text(pmc_only_csv, encoding="utf-8")
    pmc_rep = parse_rocprof_directory(pmc_dir, device=_gfx942_device())
    assert pmc_rep.primary_kernel is not None
    assert pmc_rep.primary_kernel.scratch_bytes == 256
    assert pmc_rep.primary_kernel.avg_duration_us > 0.0
    assert pmc_rep.bottleneck == "REGISTER_SPILL_BOUND"
    html_doc = format_ledger_html([], rocprof_report=pmc_rep)
    assert "8192 B" in html_doc and "/ 256 B" in html_doc

