# Copyright 2026 OpenKDA Contributors
# SPDX-License-Identifier: Apache-2.0

"""Command-line interface for OpenKDA (`openkda detect | judge | evolve | profile | report`)."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import shlex
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path

from .agent.evolver import EvolutionaryKernelAgent
from .agent.llm_client import OpenAICompatibleProposer, ScriptedProposer
from .backends.base import DeviceInfo, LanguageProfile, VendorKind
from .backends.locks import device_lock
from .backends.registry import detect_backend, list_backends
from .judge.subprocess_judge import run_subprocess_judge
from .profilers.rocprof import (
    format_profiler_feedback,
    parse_rocprof_directory,
)
from .reporting import format_ledger_html, format_ledger_markdown, load_jsonl
from .skills import skill_names_for_device


def _cpu_fallback_device() -> tuple[DeviceInfo, LanguageProfile, str, int, tuple[str, str] | None]:
    dev = DeviceInfo(
        vendor="cpu",
        index=0,
        name="Host CPU (dry-run)",
        arch="host",
        total_memory_mb=0,
        compute_units=1,
        shared_memory_bytes=0,
        l2_cache_bytes=0,
        wave_size=1,
    )
    lang = LanguageProfile(
        name="python_cpu",
        title="Python CPU Reference / Dry-Run",
        vendor="cpu",
        compiler="cpython",
        authoring_scope="Author clean pure-Python or PyTorch CPU kernels for local judge validation.",
        language_rule="Define top-level run(*args) without mutating inputs.",
    )
    return dev, lang, "cpu", 0, None


def _resolve_device(
    backend_arg: str | None,
) -> tuple[DeviceInfo, LanguageProfile, str, int, tuple[str, str] | None]:
    if backend_arg == "cpu":
        return _cpu_fallback_device()
    preferred: VendorKind | None = backend_arg  # type: ignore[assignment]
    try:
        backend = detect_backend(preferred=preferred)
        dev = backend.select_least_loaded()
        langs = backend.supported_languages()
        lang = langs[0] if langs else _cpu_fallback_device()[1]
        vis = (backend.visible_devices_env, str(dev.index)) if backend.visible_devices_env else None
        return dev, lang, backend.torch_device_type, backend.l2_flush_bytes(dev), vis
    except Exception:
        if backend_arg is not None:
            raise
        return _cpu_fallback_device()


def _cmd_detect(args: argparse.Namespace) -> int:
    if args.backend == "cpu":
        dev, _, _, flush, _ = _cpu_fallback_device()
        payload = {
            "vendor": dev.vendor,
            "device": dataclasses.asdict(dev),
            "l2_flush_bytes": flush,
            "skills": list(skill_names_for_device(dev)),
            "registered_backends": sorted(list_backends().keys()),
        }
        if args.json:
            print(json.dumps(payload, indent=2, ensure_ascii=False))
        else:
            print(f"[OpenKDA] CPU fallback | registered={', '.join(payload['registered_backends'])}")
        return 0

    try:
        backend = detect_backend(preferred=args.backend)
        devices = backend.query_devices()
        selected = min(devices, key=lambda d: (d.used_memory_mb, d.utilization_pct, d.index)) if devices else None
        if args.backend is not None and selected is None:
            raise RuntimeError(f"Requested backend {args.backend!r} found 0 accelerators.")
        flush = backend.l2_flush_bytes(selected) if selected else 0
        prof = backend.profiler_plan("trace")
        payload = {
            "vendor": backend.vendor,
            "torch_device_type": backend.torch_device_type,
            "visible_devices_env": backend.visible_devices_env,
            "devices": [dataclasses.asdict(d) for d in devices],
            "selected": dataclasses.asdict(selected) if selected else None,
            "l2_flush_bytes": flush,
            "profiler": dataclasses.asdict(prof),
            "skills": list(skill_names_for_device(selected)) if selected else [],
            "registered_backends": sorted(list_backends().keys()),
        }
    except RuntimeError as exc:
        payload = {
            "vendor": "cpu",
            "note": str(exc),
            "registered_backends": sorted(list_backends().keys()),
        }
        if args.json:
            print(json.dumps(payload, indent=2, ensure_ascii=False))
        else:
            print(f"[OpenKDA] No GPU/NPU detected ({exc}). Registered: {', '.join(payload['registered_backends'])}")
        return 0

    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        sel = payload.get("selected") or {}
        print(
            f"[OpenKDA] {payload['vendor']} | {sel.get('name', 'unknown')} ({sel.get('arch', '')}) | "
            f"L2_flush={flush // (1024 * 1024)}MB | profiler={payload['profiler']['tool']} | "
            f"skills={','.join(payload['skills']) or 'none'}"
        )
    return 0


def _parse_seeds(raw: str) -> tuple[int, ...]:
    vals = tuple(int(tok.strip()) for tok in raw.split(",") if tok.strip())
    return vals or (0,)


def _cmd_judge(args: argparse.Namespace) -> int:
    dev, _, device_type, flush_bytes, vis_env = _resolve_device(args.backend)
    if dev.vendor != "cpu":
        with device_lock(dev.vendor, dev.index):
            report = run_subprocess_judge(
                spec_path=args.spec,
                candidate_path=args.candidate,
                entrypoint=args.entrypoint,
                policy=args.policy,
                vendor=dev.vendor,
                device_name=dev.name,
                device_arch=dev.arch,
                device_type=device_type,
                visible_device_env=vis_env,
                seeds=_parse_seeds(args.seeds),
                l2_flush_bytes=flush_bytes,
                warmup=args.warmup,
                iters=args.iters,
                timeout_s=args.timeout,
                ledger_path=args.ledger,
            )
    else:
        report = run_subprocess_judge(
            spec_path=args.spec,
            candidate_path=args.candidate,
            entrypoint=args.entrypoint,
            policy=args.policy,
            vendor=dev.vendor,
            device_name=dev.name,
            device_arch=dev.arch,
            device_type=device_type,
            visible_device_env=vis_env,
            seeds=_parse_seeds(args.seeds),
            l2_flush_bytes=flush_bytes,
            warmup=args.warmup,
            iters=args.iters,
            timeout_s=args.timeout,
            ledger_path=args.ledger,
        )
    if args.json:
        print(report.to_json())
    else:
        status = "PASS" if report.all_passed else "FAIL"
        print(
            f"[OpenKDA Judge] {report.op_name} | {status} | static_gate={report.static_gate_passed} | "
            f"geomean={report.geomean_vs_baseline:.3f}x | sha256={report.candidate_sha256[:12]}"
        )
        if report.failure_summary:
            print(f"  Reason: {report.failure_summary}")
        for r in report.results:
            err_s = f"{r.max_abs_err:.2e}" if r.max_abs_err is not None else "n/a"
            rel_s = f"{r.rel_l2_err:.2e}" if r.rel_l2_err is not None else "n/a"
            print(
                f"  {r.shape_label:<24} | pass={r.passed!s:<5} | err={err_s} | "
                f"rel_l2={rel_s} | base={r.baseline_us:8.1f}us | "
                f"cand={r.candidate_us:8.1f}us | speedup={r.speedup_vs_baseline:6.2f}x"
            )
    return 0 if report.all_passed else 1


def _cmd_evolve(args: argparse.Namespace) -> int:
    dev, lang, device_type, flush_bytes, vis_env = _resolve_device(args.backend)
    if args.proposer == "openai":
        proposer = OpenAICompatibleProposer(
            base_url=args.api_base,
            model=args.model,
        )
    else:
        seed_src = args.seed_kernel.read_text(encoding="utf-8")
        proposer = ScriptedProposer([("identity dry-run", seed_src)])

    profiler_feedback = ""
    if getattr(args, "rocprof", None) is not None:
        prof_report = parse_rocprof_directory(args.rocprof, device=dev)
        profiler_feedback = format_profiler_feedback(prof_report)

    agent = EvolutionaryKernelAgent(
        proposer=proposer,
        device=dev,
        language=lang,
        device_type=device_type,
        visible_device_env=vis_env,
        l2_flush_bytes=flush_bytes,
        policy=args.policy,
        entrypoint=args.entrypoint,
        seeds=_parse_seeds(args.seeds),
        warmup=args.warmup,
        iters=args.iters,
        timeout_s=args.timeout,
        profiler_feedback=profiler_feedback,
    )
    if dev.vendor != "cpu":
        with device_lock(dev.vendor, dev.index):
            summary = agent.run(
                spec_path=args.spec,
                seed_kernel_path=args.seed_kernel,
                out_dir=args.out_dir,
                max_generations=args.generations,
                target_speedup=args.target_speedup,
                patience=args.patience,
                ledger_path=args.ledger,
            )
    else:
        summary = agent.run(
            spec_path=args.spec,
            seed_kernel_path=args.seed_kernel,
            out_dir=args.out_dir,
            max_generations=args.generations,
            target_speedup=args.target_speedup,
            patience=args.patience,
            ledger_path=args.ledger,
        )
    if args.json:
        print(json.dumps(dataclasses.asdict(summary), indent=2, ensure_ascii=False))
    else:
        print(
            f"[OpenKDA Evolve] {summary.op_name} on {summary.device_name} ({summary.device_arch}) | "
            f"seed={summary.seed_speedup:.3f}x -> best={summary.best_speedup:.3f}x | "
            f"valid={summary.valid_candidates} static_rej={summary.static_rejections} "
            f"fails={summary.runtime_failures}"
        )
        if summary.best_candidate_path:
            print(
                f"  Best kernel: {summary.best_candidate_path} "
                f"(sha256={summary.best_candidate_sha256[:12]})"
            )
    return 0 if summary.best_candidate_sha256 else 1


def _cmd_profile(args: argparse.Namespace) -> int:
    dev, _, _, _, vis_env = _resolve_device(args.backend)
    if args.input is None and not args.run:
        raise SystemExit("openkda profile requires either --input <csv_or_dir> or --run '<cmd>'.")

    target_path = args.input
    tmp_dir_ctx = None
    if args.run:
        run_tokens = shlex.split(args.run)
        if not run_tokens:
            raise SystemExit("openkda profile --run received an empty command.")
        rocprof_bin = shutil.which("rocprofv3")
        if not rocprof_bin:
            raise RuntimeError("rocprofv3 not found in PATH; pass --input <csv_or_dir> to analyze offline.")
        out_dir = args.out_dir
        if out_dir is None:
            tmp_dir_ctx = tempfile.TemporaryDirectory(prefix="openkda_rocprof_")
            out_dir = Path(tmp_dir_ctx.name)
        else:
            out_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            rocprof_bin,
            "--kernel-trace",
            "--stats",
            "--output-format",
            "csv",
            "-d",
            str(out_dir),
        ]
        if args.pmc:
            pmc_tokens = [tok for tok in re.split(r"[\s,]+", args.pmc.strip()) if tok]
            if pmc_tokens:
                cmd.extend(["--pmc", *pmc_tokens])
        cmd.extend(["--", *run_tokens])
        env = dict(os.environ)
        if vis_env is not None:
            env[vis_env[0]] = vis_env[1]
        if dev.vendor != "cpu":
            with device_lock(dev.vendor, dev.index):
                proc = subprocess.run(cmd, env=env, timeout=180, check=False)
        else:
            proc = subprocess.run(cmd, env=env, timeout=180, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"rocprofv3 exited with status {proc.returncode}")
        target_path = out_dir

    try:
        assert target_path is not None
        report = parse_rocprof_directory(target_path, device=dev)
        if args.json:
            print(json.dumps(dataclasses.asdict(report), indent=2, ensure_ascii=False))
        else:
            print(format_profiler_feedback(report))
        return 0
    finally:
        if tmp_dir_ctx is not None:
            tmp_dir_ctx.cleanup()


def _cmd_report(args: argparse.Namespace) -> int:
    entries: list[dict] = []
    for ledger_path in args.ledger:
        entries.extend(load_jsonl(ledger_path))

    trajectories = load_jsonl(args.trajectory) if args.trajectory else []
    rocprof_report = parse_rocprof_directory(args.rocprof) if args.rocprof else None

    if args.format == "json":
        rendered = json.dumps(entries, indent=2, ensure_ascii=False)
    elif args.format == "html":
        rendered = format_ledger_html(
            entries,
            trajectories=trajectories,
            rocprof_report=rocprof_report,
            title=args.title,
        )
    else:
        rendered = format_ledger_markdown(entries)

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    else:
        print(rendered)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="openkda",
        description="OpenKDA: Open Multi-Backend Kernel Design Agent CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_det = sub.add_parser("detect", help="Detect hardware backend without pynvml")
    p_det.add_argument(
        "--backend",
        choices=["amd_rocm", "metax_maca", "ascend_npu", "nvidia_cuda", "cpu"],
        default=None,
    )
    p_det.add_argument("--json", action="store_true")
    p_det.set_defaults(func=_cmd_detect)

    p_judge = sub.add_parser("judge", help="Run isolated subprocess anti-cheat judge")
    p_judge.add_argument("--spec", type=Path, required=True)
    p_judge.add_argument("--candidate", type=Path, required=True)
    p_judge.add_argument("--entrypoint", default="run")
    p_judge.add_argument("--policy", choices=["pure_triton", "permissive"], default="pure_triton")
    p_judge.add_argument(
        "--backend",
        choices=["amd_rocm", "metax_maca", "ascend_npu", "nvidia_cuda", "cpu"],
        default=None,
    )
    p_judge.add_argument("--seeds", default="0,1337,2027")
    p_judge.add_argument("--warmup", type=int, default=5)
    p_judge.add_argument("--iters", type=int, default=15)
    p_judge.add_argument("--timeout", type=float, default=120.0)
    p_judge.add_argument("--ledger", type=Path, default=None)
    p_judge.add_argument("--json", action="store_true")
    p_judge.set_defaults(func=_cmd_judge)

    p_ev = sub.add_parser("evolve", help="Run autonomous multi-generation kernel search")
    p_ev.add_argument("--spec", type=Path, required=True)
    p_ev.add_argument("--seed-kernel", type=Path, required=True)
    p_ev.add_argument("--out-dir", type=Path, required=True)
    p_ev.add_argument("--entrypoint", default="run")
    p_ev.add_argument("--policy", choices=["pure_triton", "permissive"], default="pure_triton")
    p_ev.add_argument("--proposer", choices=["openai", "scripted"], default="openai")
    p_ev.add_argument("--api-base", default=None)
    p_ev.add_argument("--model", default=None)
    p_ev.add_argument("--generations", type=int, default=5)
    p_ev.add_argument("--target-speedup", type=float, default=None)
    p_ev.add_argument("--patience", type=int, default=None)
    p_ev.add_argument(
        "--backend",
        choices=["amd_rocm", "metax_maca", "ascend_npu", "nvidia_cuda", "cpu"],
        default=None,
    )
    p_ev.add_argument("--seeds", default="0,1337,2027")
    p_ev.add_argument("--warmup", type=int, default=5)
    p_ev.add_argument("--iters", type=int, default=15)
    p_ev.add_argument("--timeout", type=float, default=120.0)
    p_ev.add_argument("--ledger", type=Path, default=None)
    p_ev.add_argument(
        "--rocprof",
        type=Path,
        default=None,
        help="Optional rocprofv3 CSV/directory to inject hardware counter diagnosis into prompts",
    )
    p_ev.add_argument("--json", action="store_true")
    p_ev.set_defaults(func=_cmd_evolve)

    p_prof = sub.add_parser(
        "profile", help="Parse rocprofv3 counters or run rocprofv3 live for bottleneck diagnosis"
    )
    p_prof.add_argument("--input", type=Path, default=None, help="Existing rocprofv3 CSV or output directory")
    p_prof.add_argument("--run", default=None, help="Command to profile live with rocprofv3")
    p_prof.add_argument("--pmc", default=None, help="Optional rocprofv3 --pmc counter list")
    p_prof.add_argument("--out-dir", type=Path, default=None, help="Directory for live rocprofv3 output")
    p_prof.add_argument(
        "--backend",
        choices=["amd_rocm", "metax_maca", "ascend_npu", "nvidia_cuda", "cpu"],
        default=None,
    )
    p_prof.add_argument("--json", action="store_true")
    p_prof.set_defaults(func=_cmd_profile)

    p_rep = sub.add_parser("report", help="Render JSONL ledger(s) as Markdown, JSON, or HTML dashboard")
    p_rep.add_argument(
        "--ledger",
        type=Path,
        action="append",
        required=True,
        help="JSONL ledger path (repeatable to combine multiple architectures)",
    )
    p_rep.add_argument("--format", choices=["md", "json", "html"], default="md")
    p_rep.add_argument("--out", type=Path, default=None, help="Optional output file path")
    p_rep.add_argument("--trajectory", type=Path, default=None, help="Optional evolution trajectory.jsonl")
    p_rep.add_argument("--rocprof", type=Path, default=None, help="Optional rocprofv3 CSV or directory")
    p_rep.add_argument("--title", default="OpenKDA Multi-Backend Verification Dashboard")
    p_rep.set_defaults(func=_cmd_report)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
