#!/usr/bin/env python3
# Copyright 2026 OpenKDA Contributors
# SPDX-License-Identifier: Apache-2.0

"""Run the 3-operator SGLang/KDA OpenKDA benchmark suite + live rocprofv3 capture on AMD ROCm.

Evaluates three real Kimi Delta Attention / SGLang operators in isolated child
subprocesses with 512 MB cold-MALL flushing and Stage 0 AST anti-cheat gating:
  1. ``kda_l2norm_fwd`` (Gen-0 seed vs Gen-1 evolved D=96 split + autotuned kernel)
  2. ``fused_kda_gate`` (per-channel KDA decay gate)
  3. ``fused_rmsnorm_gated`` (KDA/GDN output RMSNorm * SiLU fusion)

Optionally captures real ``rocprofv3 --kernel-trace --stats`` output and renders
an offline multi-architecture HTML dashboard combining AMD gfx942 & MetaX C550 ledgers.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from openkda.backends.locks import device_lock  # noqa: E402
from openkda.backends.registry import detect_backend  # noqa: E402
from openkda.judge.subprocess_judge import run_subprocess_judge  # noqa: E402
from openkda.profilers.rocprof import (  # noqa: E402
    format_profiler_feedback,
    parse_rocprof_directory,
)
from openkda.reporting import (  # noqa: E402
    format_ledger_html,
    format_ledger_markdown,
    load_jsonl,
)

TASKS = (
    ("kda_l2norm_seed", ROOT / "examples/tasks/kda_l2norm_spec.py", ROOT / "examples/tasks/kda_l2norm_seed.py"),
    ("kda_l2norm_evolved", ROOT / "examples/tasks/kda_l2norm_spec.py", ROOT / "examples/tasks/kda_l2norm_evolved.py"),
    ("fused_kda_gate_seed", ROOT / "examples/tasks/fused_kda_gate_spec.py", ROOT / "examples/tasks/fused_kda_gate_seed.py"),
    ("fused_rmsnorm_gated_seed", ROOT / "examples/tasks/fused_rmsnorm_gated_spec.py", ROOT / "examples/tasks/fused_rmsnorm_gated_seed.py"),
)


def main() -> int:
    parser = argparse.ArgumentParser(description="OpenKDA 3-Op SGLang/KDA AMD ROCm Suite + rocprofv3")
    parser.add_argument("--fla-repo", type=Path, default=None, help="Optional fla-org/flash-linear-attention path")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "evidence/amd_suite")
    parser.add_argument("--warmup", type=int, default=6)
    parser.add_argument("--iters", type=int, default=15)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--skip-rocprof", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = args.out_dir / "amd_gfx942_suite_ledger.jsonl"
    if ledger_path.exists():
        ledger_path.unlink()

    backend = detect_backend(preferred="amd_rocm")
    dev = backend.select_least_loaded()
    flush_bytes = backend.l2_flush_bytes(dev)
    vis_env = (backend.visible_devices_env, str(dev.index)) if backend.visible_devices_env else None
    extra_pp = [args.fla_repo] if args.fla_repo and args.fla_repo.is_dir() else []

    print(
        f"[OpenKDA Suite] Device: {dev.name} ({dev.arch}, {dev.compute_units} CUs, "
        f"{dev.total_memory_mb} MiB) | Cold-MALL flush={flush_bytes // (1024 * 1024)} MB"
    )

    all_ok = True
    rocprof_report = None
    with device_lock(dev.vendor, dev.index):
        for label, spec_path, cand_path in TASKS:
            # Show exact upstream baseline source (fla vs PyTorch fallback)
            spec_obj = importlib.util.spec_from_file_location(f"spec_{label}", spec_path)
            bsrc = "unknown"
            if spec_obj and spec_obj.loader:
                saved_sys = list(sys.path)
                for p in extra_pp:
                    if str(p) not in sys.path:
                        sys.path.insert(0, str(p))
                try:
                    smod = importlib.util.module_from_spec(spec_obj)
                    spec_obj.loader.exec_module(smod)
                    bsrc = getattr(smod, "BASELINE_SOURCE", "unknown")
                finally:
                    sys.path[:] = saved_sys
            print(f"\n--- Judging {label} ({cand_path.name} | baseline={bsrc}) ---")
            report = run_subprocess_judge(
                spec_path=spec_path,
                candidate_path=cand_path,
                policy="pure_triton",
                vendor=dev.vendor,
                device_name=dev.name,
                device_arch=dev.arch,
                device_type=backend.torch_device_type,
                visible_device_env=vis_env,
                seeds=(0, 1337, 2027),
                l2_flush_bytes=flush_bytes,
                warmup=args.warmup,
                iters=args.iters,
                timeout_s=args.timeout,
                ledger_path=ledger_path,
                extra_pythonpath=extra_pp,
            )
            all_ok = all_ok and report.all_passed
            print(
                f"  {label}: passed={report.all_passed} static={report.static_gate_passed} "
                f"vs_base={report.geomean_vs_baseline:.2f}x vs_ref={report.geomean_vs_reference or 0.0:.2f}x"
            )
            if report.failure_summary:
                print(f"  FAILURE: {report.failure_summary}")
            for r in report.results:
                rel_s = f"{r.rel_l2_err:.2e}" if r.rel_l2_err is not None else "n/a"
                print(
                    f"    {r.shape_label:<32} base={r.baseline_us:7.1f}us cand={r.candidate_us:7.1f}us "
                    f"sp={r.speedup_vs_baseline:5.2f}x rel_l2={rel_s}"
                )

        # Normalize host absolute candidate paths in ledger before downstream consumption
        if ledger_path.is_file():
            norm_lines: list[str] = []
            for raw_line in ledger_path.read_text(encoding="utf-8").splitlines():
                if not raw_line.strip():
                    continue
                rec = json.loads(raw_line)
                cp = str(rec.get("candidate_path", ""))
                try:
                    rel = Path(cp).resolve().relative_to(ROOT.resolve())
                    rec["candidate_path"] = f"openkda-multi-backend/{rel.as_posix()}"
                except ValueError:
                    pass
                norm_lines.append(json.dumps(rec, ensure_ascii=False))
            ledger_path.write_text("\n".join(norm_lines) + "\n", encoding="utf-8")

        rocprof_bin = shutil.which("rocprofv3")
        if rocprof_bin and not args.skip_rocprof:
            prof_dir = args.out_dir / "rocprof_kda"
            prof_dir.mkdir(parents=True, exist_ok=True)
            # Profile fixed-config kda_l2norm_seed (30 reps, lightweight torch.ones init)
            # so autotune trial configs and RNG kernels do not skew hardware counters.
            probe_code = (
                "import sys, torch; "
                f"sys.path.insert(0, {str(ROOT / 'examples/tasks')!r}); "
                "import kda_l2norm_seed as k; "
                "x = torch.ones(16384, 32, 128, device='cuda', dtype=torch.bfloat16); "
                "k.run(x); torch.cuda.synchronize(); "
                "[k.run(x) for _ in range(30)]; torch.cuda.synchronize()"
            )
            env = dict(os.environ)
            if vis_env is not None:
                env[vis_env[0]] = vis_env[1]
            # On ROCm 7.2 gfx942, requesting >2 incompatible PMC blocks in a single pass
            # can trigger rocprofv3 error code 38 and hang inside its signal handler.
            # Try compact 2-counter HBM bandwidth group with strict timeout, then fall back cleanly.
            candidate_cmds = [
                [
                    rocprof_bin,
                    "--kernel-trace",
                    "--stats",
                    "--output-format",
                    "csv",
                    "--pmc",
                    "FETCH_SIZE",
                    "WRITE_SIZE",
                    "-d",
                    str(prof_dir),
                    "--",
                    sys.executable,
                    "-c",
                    probe_code,
                ],
                [
                    rocprof_bin,
                    "--kernel-trace",
                    "--stats",
                    "--output-format",
                    "csv",
                    "--pmc",
                    "FETCH_SIZE",
                    "-d",
                    str(prof_dir),
                    "--",
                    sys.executable,
                    "-c",
                    probe_code,
                ],
                [
                    rocprof_bin,
                    "--kernel-trace",
                    "--stats",
                    "--output-format",
                    "csv",
                    "-d",
                    str(prof_dir),
                    "--",
                    sys.executable,
                    "-c",
                    probe_code,
                ],
            ]
            print(f"\n--- Running live rocprofv3 capture ({prof_dir}) ---")
            proc = None
            for attempt_cmd in candidate_cmds:
                if prof_dir.exists():
                    shutil.rmtree(prof_dir, ignore_errors=True)
                prof_dir.mkdir(parents=True, exist_ok=True)
                try:
                    proc = subprocess.run(
                        attempt_cmd, env=env, capture_output=True, text=True, timeout=60, check=False
                    )
                except subprocess.TimeoutExpired:
                    proc = None
                    continue
                if proc.returncode == 0:
                    break
            if proc is not None and proc.returncode == 0:
                rocprof_report = parse_rocprof_directory(prof_dir, device=dev)
                print(format_profiler_feedback(rocprof_report))
                (args.out_dir / "rocprof_summary.json").write_text(
                    json.dumps(dataclasses.asdict(rocprof_report), indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
            else:
                detail = (
                    (proc.stderr or proc.stdout)[-300:]
                    if proc is not None
                    else "rocprofv3 timed out after 60s"
                )
                print(f"rocprofv3 failed: {detail}")

    entries = load_jsonl(ledger_path)
    print("\n=== AMD SUITE MARKDOWN LEADERBOARD ===")
    print(format_ledger_markdown(entries))

    combined_entries = list(entries)
    metax_ledger = ROOT / "evidence/metax_c550_ledger.jsonl"
    if metax_ledger.is_file():
        combined_entries.extend(load_jsonl(metax_ledger))
    html_path = args.out_dir / "openkda_dashboard.html"
    html_path.write_text(
        format_ledger_html(
            combined_entries,
            rocprof_report=rocprof_report,
            title="OpenKDA Multi-Backend Real-Silicon Dashboard (AMD gfx942 + MetaX C550)",
        ),
        encoding="utf-8",
    )
    print(f"\nHTML dashboard written to: {html_path}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
