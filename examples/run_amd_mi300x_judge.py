# Copyright 2026 OpenKDA Contributors
# SPDX-License-Identifier: Apache-2.0

"""Run OpenKDA's isolated subprocess judge & optional autonomous agent live on AMD ROCm.

Evaluates pure-Triton kernels on AMD MI300X (`gfx942`), Radeon AI PRO R9700 (`gfx1201`),
or Strix Halo (`gfx1151`) strictly against real upstream baselines
(`fla.modules.l2norm.l2norm_fwd` when `fla-org/flash-linear-attention` is installed,
or PyTorch `torch.nn.functional.normalize`) — zero hand-written strawman baselines.
"""

from __future__ import annotations

import argparse
import os
import subprocess
from dataclasses import replace
from pathlib import Path

import torch
import triton

from openkda import (
    AMDROCmBackend,
    EvolutionaryKernelAgent,
    OpenAICompatibleProposer,
    detect_backend,
    run_subprocess_judge,
)


def measure_rooflines() -> str:
    lines: list[str] = ["=== AMD ROCm Live Roofline Check ==="]
    for dt in (torch.float32, torch.float16, torch.bfloat16):
        a = torch.randn(256, 2048, 128, device="cuda", dtype=dt)
        b = torch.randn(256, 128, 2048, device="cuda", dtype=dt)
        for _ in range(3):
            torch.bmm(a, b)
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(5):
            torch.bmm(a, b)
        e.record()
        torch.cuda.synchronize()
        ms = s.elapsed_time(e) / 5.0
        flops = 256 * 2 * 2048 * 2048 * 128
        lines.append(
            f"  GEMM {str(dt).split('.')[-1]:<8}: {ms * 1000:8.1f} us -> {flops / (ms * 1e9):6.1f} TFLOPS"
        )

    src = torch.randn(128 * 1024 * 1024, device="cuda", dtype=torch.float32)
    dst = torch.empty_like(src)
    for _ in range(3):
        dst.copy_(src)
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(10):
        dst.copy_(src)
    e.record()
    torch.cuda.synchronize()
    ms = s.elapsed_time(e) / 10.0
    gb_s = (2 * src.numel() * 4) / (ms * 1e6)
    lines.append(f"  HBM Copy (1 GB RW): {ms * 1000:6.1f} us -> {gb_s:6.1f} GB/s")
    summary = "\n".join(lines)
    print("\n" + summary)
    return summary


def maybe_capture_rocprof_summary(backend: AMDROCmBackend, out_dir: Path) -> str:
    plan = backend.profiler_plan(str(out_dir / "rocprof_trace"))
    if not plan.available or plan.tool != "rocprofv3":
        return f"Profiler fallback: {plan.tool} ({plan.notes})"
    probe = subprocess.run(
        ["rocprofv3", "--version"], capture_output=True, text=True, timeout=10, check=False
    )
    ver = (probe.stdout or probe.stderr).strip().splitlines()[0] if (probe.stdout or probe.stderr) else "available"
    return f"rocprofv3 ready ({ver}); command prefix: {' '.join(plan.command_prefix)}"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="OpenKDA live AMD ROCm subprocess judge & optional evolutionary search"
    )
    parser.add_argument(
        "--ledger",
        type=Path,
        default=Path("evidence/amd_mi300x_ledger.jsonl"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("evidence/mi300x_evolve"),
    )
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--iters", type=int, default=21)
    parser.add_argument(
        "--evolve-generations",
        type=int,
        default=0,
        help="If >0 and OPENKDA_API_KEY is set, run live LLM evolutionary search after seed check",
    )
    parser.add_argument(
        "--fla-repo",
        type=Path,
        default=None,
        help="Optional path to fla-org/flash-linear-attention checkout for real upstream baseline",
    )
    args = parser.parse_args()

    backend = detect_backend()
    if not isinstance(backend, AMDROCmBackend):
        raise TypeError(
            f"Expected AMDROCmBackend on ROCm host, got {type(backend).__name__}"
        )

    dev = backend.select_least_loaded()
    flush_bytes = backend.l2_flush_bytes(dev)
    prof_summary = maybe_capture_rocprof_summary(backend, args.out_dir)
    print(
        f"[OpenKDA] Detected {backend.vendor} | {dev.name} ({dev.arch}) | "
        f"{dev.total_memory_mb} MiB | CUs={dev.compute_units} | wave={dev.wave_size} | "
        f"hip={getattr(torch.version, 'hip', 'n/a')} | triton={triton.__version__} | "
        f"L2_flush={flush_bytes // (1024 * 1024)} MB | {prof_summary}"
    )

    roofline_summary = measure_rooflines()
    tasks_dir = Path(__file__).resolve().parent / "tasks"
    spec_path = tasks_dir / "kda_l2norm_spec.py"
    seed_path = tasks_dir / "kda_l2norm_seed.py"
    extra_pp = (args.fla_repo,) if args.fla_repo and args.fla_repo.is_dir() else ()

    if args.ledger.exists():
        args.ledger.unlink()

    report = run_subprocess_judge(
        spec_path=spec_path,
        candidate_path=seed_path,
        entrypoint="run",
        policy="pure_triton",
        vendor=backend.vendor,
        device_name=dev.name,
        device_arch=dev.arch,
        device_type=backend.torch_device_type,
        seeds=(0, 1337, 2027),
        l2_flush_bytes=flush_bytes,
        warmup=args.warmup,
        iters=args.iters,
        timeout_s=180.0,
        extra_pythonpath=extra_pp,
    )
    clean_report = replace(
        report, candidate_path="openkda-multi-backend/examples/tasks/kda_l2norm_seed.py"
    )
    clean_report.append_jsonl(args.ledger)

    print(
        f"\n=== OpenKDA Subprocess Judge (AMD ROCm): {clean_report.op_name} "
        f"(passed={clean_report.all_passed}, static_gate={clean_report.static_gate_passed}) ==="
    )
    print(
        f"Geomean vs Real Upstream Baseline: {clean_report.geomean_vs_baseline:.2f}x | "
        f"Geomean vs FP32 Ref: {clean_report.geomean_vs_reference or 0.0:.2f}x"
    )
    if clean_report.failure_summary:
        print(f"Failure summary: {clean_report.failure_summary}")
    for r in clean_report.results:
        print(
            f"  {r.shape_label:<24} | pass={r.passed!s:<5} | err={r.max_abs_err:.2e} | "
            f"rel_l2={r.rel_l2_err:.2e} | base={r.baseline_us:7.1f}us | "
            f"cand={r.candidate_us:7.1f}us | vsBase={r.speedup_vs_baseline:5.2f}x"
        )

    if args.evolve_generations > 0 and (
        os.environ.get("OPENKDA_API_KEY") or os.environ.get("OPENKDA_API_BASE")
    ):
        lang = backend.supported_languages()[0]
        agent = EvolutionaryKernelAgent(
            proposer=OpenAICompatibleProposer(),
            device=dev,
            language=lang,
            device_type=backend.torch_device_type,
            visible_device_env=(backend.visible_devices_env, str(dev.index)),
            l2_flush_bytes=flush_bytes,
            policy="pure_triton",
            seeds=(0, 1337, 2027),
            warmup=args.warmup,
            iters=args.iters,
            timeout_s=180.0,
            profiler_feedback=f"{roofline_summary}\n{prof_summary}",
            extra_pythonpath=extra_pp,
        )
        summary = agent.run(
            spec_path=spec_path,
            seed_kernel_path=seed_path,
            out_dir=args.out_dir,
            max_generations=args.evolve_generations,
            ledger_path=args.out_dir / "evolve_ledger.jsonl",
        )
        print(
            f"\n[OpenKDA Evolve] seed={summary.seed_speedup:.2f}x -> best={summary.best_speedup:.2f}x | "
            f"valid={summary.valid_candidates} static_rej={summary.static_rejections} "
            f"fails={summary.runtime_failures}"
        )

    print(f"\n[OpenKDA] AMD ROCm ledger written to {args.ledger}")
    return 0 if clean_report.all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
