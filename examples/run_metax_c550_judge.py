# Copyright 2026 OpenKDA Contributors
# SPDX-License-Identifier: Apache-2.0

"""Run OpenKDA's anti-cheat isolated judge live on MetaX C550 silicon.

Verifies MetaX-tuned SGLang operators (extend_attention & context_attention)
through OpenKDA's hardware-agnostic backend layer (`MetaXMACABackend`) and
cold-L2 paired ABBA judge (`run_abba_judge`), emitting a tamper-evident JSONL
evidence ledger.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

from openkda import MetaXMACABackend, detect_backend
from openkda.judge import run_abba_judge


def judge_extend_attention(
    repo_root: Path,
    backend: MetaXMACABackend,
    device_name: str,
    device_arch: str,
    l2_flush_bytes: int,
    warmup: int,
    iters: int,
):
    from baseline import extend_attention as workload
    import flaggems_sglang
    from flaggems_sglang.ops.extend_attention import extend_attention as generic_op
    from flaggems_sglang.reference import get_reference

    ref_fn = get_reference("extend_attention")
    cand_fn = flaggems_sglang.extend_attention
    cand_path = (
        repo_root
        / "src/flaggems_sglang/runtime/backend/_metax/ops/extend_attention.py"
    )

    shapes = list(workload.SHAPES) + list(workload.MORE_SHAPES)
    cases = [
        (
            f"B={s[0]}_N={s[1]}_Hq={s[2]}_Hkv={s[3]}_D={s[4]}_bf16",
            workload.build_case(s, torch.bfloat16, flaggems_sglang.device),
        )
        for s in shapes
    ]
    report = run_abba_judge(
        op_name="extend_attention",
        vendor=backend.vendor,
        device_name=device_name,
        device_arch=device_arch,
        device_type=backend.torch_device_type,
        candidate_path=cand_path,
        candidate_fn=cand_fn,
        baseline_fn=generic_op,
        reference_fn=ref_fn,
        cases=cases,
        l2_flush_bytes=l2_flush_bytes,
        warmup=warmup,
        iters=iters,
        atol=1e-2,
        rtol=1e-2,
        allowed_mutated_indices=(),
    )
    return report


def judge_context_attention(
    repo_root: Path,
    backend: MetaXMACABackend,
    device_name: str,
    device_arch: str,
    l2_flush_bytes: int,
    warmup: int,
    iters: int,
):
    from baseline import context_attention as workload
    import flaggems_sglang
    from flaggems_sglang.ops.context_attention import (
        context_attention as generic_op,
    )
    from flaggems_sglang.reference import get_reference

    ref_fn = get_reference("context_attention")
    cand_fn = flaggems_sglang.context_attention
    cand_path = (
        repo_root
        / "src/flaggems_sglang/runtime/backend/_metax/ops/context_attention.py"
    )

    shapes = list(workload.SHAPES) + list(workload.MORE_SHAPES)
    cases = [
        (
            f"B={s[0]}_S={s[1]}_H={s[2]}_D={s[3]}_fp32",
            workload.build_case(s, torch.float32, flaggems_sglang.device),
        )
        for s in shapes
    ]
    report = run_abba_judge(
        op_name="context_attention",
        vendor=backend.vendor,
        device_name=device_name,
        device_arch=device_arch,
        device_type=backend.torch_device_type,
        candidate_path=cand_path,
        candidate_fn=cand_fn,
        baseline_fn=generic_op,
        reference_fn=ref_fn,
        cases=cases,
        l2_flush_bytes=l2_flush_bytes,
        warmup=warmup,
        iters=iters,
        atol=1e-2,
        rtol=1e-2,
        allowed_mutated_indices=(),
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="OpenKDA live MetaX C550 judge")
    parser.add_argument(
        "--flaggems-repo",
        type=Path,
        default=Path("/data/work/FlagGems-sglang"),
        help="Path to FlagGems-sglang checkout on MetaX host",
    )
    parser.add_argument(
        "--ops",
        nargs="+",
        default=["extend_attention", "context_attention"],
        choices=["extend_attention", "context_attention"],
    )
    parser.add_argument(
        "--ledger",
        type=Path,
        default=Path("evidence/metax_c550_ledger.jsonl"),
    )
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--iters", type=int, default=21)
    args = parser.parse_args()

    sys.path.insert(0, str(args.flaggems_repo))
    sys.path.insert(0, str(args.flaggems_repo / "src"))

    backend = detect_backend()
    if not isinstance(backend, MetaXMACABackend):
        raise RuntimeError(
            f"Expected MetaXMACABackend on this host, got {type(backend).__name__}"
        )

    dev = backend.select_least_loaded()
    flush_bytes = backend.l2_flush_bytes(dev)
    print(
        f"[OpenKDA] Detected {backend.vendor} | {dev.name} ({dev.arch}) | "
        f"{dev.total_memory_mb} MiB | driver={dev.driver_version} | "
        f"sdk={dev.sdk_version} | L2_flush={flush_bytes // (1024 * 1024)} MB"
    )

    if args.ledger.exists():
        args.ledger.unlink()

    all_ok = True
    for op in args.ops:
        if op == "extend_attention":
            rep = judge_extend_attention(
                args.flaggems_repo,
                backend,
                dev.name,
                dev.arch,
                flush_bytes,
                args.warmup,
                args.iters,
            )
        else:
            rep = judge_context_attention(
                args.flaggems_repo,
                backend,
                dev.name,
                dev.arch,
                flush_bytes,
                args.warmup,
                args.iters,
            )

        # Normalize candidate_path to repo-relative POSIX string for portable ledgers
        try:
            rel_path = Path(rep.candidate_path).relative_to(args.flaggems_repo).as_posix()
        except ValueError:
            rel_path = Path(rep.candidate_path).name

        from dataclasses import replace

        rep_clean = replace(rep, candidate_path=f"FlagGems-sglang/{rel_path}")
        rep_clean.append_jsonl(args.ledger)

        print(f"\n=== OpenKDA Judge: {rep_clean.op_name} (passed={rep_clean.all_passed}) ===")
        print(f"SHA256: {rep_clean.candidate_sha256}")
        print(
            f"Geomean vs Generic: {rep_clean.geomean_vs_baseline:.2f}x | "
            f"Geomean vs Torch Ref: {rep_clean.geomean_vs_reference or 0.0:.2f}x"
        )
        for r in rep_clean.results:
            ref_str = (
                f"{r.speedup_vs_reference:6.2f}x"
                if r.speedup_vs_reference is not None
                else "   n/a"
            )
            print(
                f"  {r.shape_label:<32} | pass={str(r.passed):<5} | err={r.max_abs_err:.2e} | "
                f"base={r.baseline_us:9.1f}us | cand={r.candidate_us:9.1f}us | "
                f"vsBase={r.speedup_vs_baseline:6.2f}x | vsRef={ref_str}"
            )
        all_ok = all_ok and rep_clean.all_passed

    print(f"\n[OpenKDA] Ledger written to {args.ledger}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
