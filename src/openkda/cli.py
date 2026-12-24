# Copyright 2026 OpenKDA Contributors
# SPDX-License-Identifier: Apache-2.0

"""Command-line interface for OpenKDA (`openkda detect | judge | evolve | report`)."""

from __future__ import annotations

import argparse
import dataclasses
import json
from collections.abc import Sequence
from pathlib import Path

from .agent.evolver import EvolutionaryKernelAgent
from .agent.llm_client import OpenAICompatibleProposer, ScriptedProposer
from .backends.base import DeviceInfo, LanguageProfile, VendorKind
from .backends.locks import device_lock
from .backends.registry import detect_backend, list_backends
from .judge.subprocess_judge import run_subprocess_judge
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
            print(
                f"  {r.shape_label:<24} | pass={r.passed!s:<5} | err={r.max_abs_err:.2e} | "
                f"rel_l2={r.rel_l2_err:.2e} | base={r.baseline_us:8.1f}us | "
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


def format_ledger_markdown(entries: Sequence[dict]) -> str:
    """Render tamper-evident JSONL ledger rows as a Markdown evaluation table."""
    lines = [
        "| # | Operator | Device | Isolation | Static | Pass | Geomean vs Base | Geomean vs Ref | SHA-256 |",
        "| :-: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for idx, row in enumerate(entries, start=1):
        dev = f"{row.get('device_name', '')} ({row.get('device_arch', '')})"
        iso = row.get("isolation_mode", "in_process")
        sg = "PASS" if row.get("static_gate_passed", True) else "FAIL"
        ok = "PASS" if row.get("all_passed") else "FAIL"
        g_base = f"{float(row.get('geomean_vs_baseline', 0.0)):.2f}x"
        g_ref_raw = row.get("geomean_vs_reference")
        g_ref = f"{float(g_ref_raw):.2f}x" if g_ref_raw is not None else "n/a"
        sha = str(row.get("candidate_sha256", ""))[:12]
        lines.append(
            f"| {idx} | `{row.get('op_name', '')}` | {dev} | {iso} | {sg} | {ok} | {g_base} | {g_ref} | `{sha}` |"
        )
    return "\n".join(lines)


def _cmd_report(args: argparse.Namespace) -> int:
    if not args.ledger.is_file():
        raise FileNotFoundError(f"Ledger file not found: {args.ledger}")
    entries = [
        json.loads(line)
        for line in args.ledger.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.format == "json":
        print(json.dumps(entries, indent=2, ensure_ascii=False))
    else:
        print(format_ledger_markdown(entries))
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
    p_ev.add_argument("--json", action="store_true")
    p_ev.set_defaults(func=_cmd_evolve)

    p_rep = sub.add_parser("report", help="Render JSONL ledger as Markdown or JSON")
    p_rep.add_argument("--ledger", type=Path, required=True)
    p_rep.add_argument("--format", choices=["md", "json"], default="md")
    p_rep.set_defaults(func=_cmd_report)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
