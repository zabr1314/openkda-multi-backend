# Copyright 2026 OpenKDA Contributors
# SPDX-License-Identifier: Apache-2.0

"""Isolated child worker process for OpenKDA candidate evaluation.

Invoked strictly by :mod:`openkda.judge.subprocess_judge` via
``python -m openkda.judge._worker``. Captures spec symbols, timer primitives,
and parent verification nonce BEFORE importing untrusted candidate code.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

from .isolated_judge import (
    JudgeReport,
    ShapeResult,
    _maybe_torch,
    check_anti_cheat_detailed,
    check_cross_call_storage_reuse,
    compute_abba_timing,
    geomean,
    sha256_file,
    snapshot_value,
    timed_median_us_with_output,
)


def _load_module(module_name: str, file_path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module from {file_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _build_flush_buf(l2_flush_bytes: int, device_type: str) -> Any | None:
    if l2_flush_bytes <= 0:
        return None
    torch_mod = _maybe_torch()
    if torch_mod is None:
        return None
    if device_type == "cuda" and torch_mod.cuda.is_available():
        return torch_mod.empty(l2_flush_bytes // 4, dtype=torch_mod.int32, device="cuda")
    if (
        device_type == "npu"
        and hasattr(torch_mod, "npu")
        and torch_mod.npu.is_available()
    ):
        return torch_mod.empty(l2_flush_bytes // 4, dtype=torch_mod.int32, device="npu")
    return None


def evaluate_in_worker(
    *,
    spec_path: Path,
    candidate_path: Path,
    entrypoint: str,
    vendor: str,
    device_name: str,
    device_arch: str,
    device_type: str,
    seeds: tuple[int, ...],
    l2_flush_bytes: int,
    warmup: int,
    iters: int,
) -> JudgeReport:
    # Capture trusted references & load task spec BEFORE importing candidate code
    perf_counter_fn = time.perf_counter
    torch_mod = _maybe_torch()
    spec_mod = _load_module("_openkda_task_spec", spec_path)

    op_name = str(getattr(spec_mod, "OP_NAME", spec_path.stem))
    shapes = list(spec_mod.SHAPES)
    if not shapes:
        raise ValueError("Task spec must define at least one shape in SHAPES")
    make_inputs = spec_mod.make_inputs
    baseline_fn = spec_mod.baseline_fn
    reference_fn = getattr(spec_mod, "reference_fn", None)
    atol = float(getattr(spec_mod, "ATOL", 1e-2))
    rtol = float(getattr(spec_mod, "RTOL", 1e-2))
    max_rel_l2 = float(getattr(spec_mod, "MAX_REL_L2", 0.25))
    allowed_mutated = tuple(getattr(spec_mod, "ALLOWED_MUTATED_INDICES", ()))

    # Remove task spec handle from sys.modules before loading untrusted candidate
    sys.modules.pop("_openkda_task_spec", None)

    cand_digest = sha256_file(candidate_path)
    cand_mod = _load_module("_openkda_candidate", candidate_path)
    if not hasattr(cand_mod, entrypoint):
        raise AttributeError(
            f"Candidate {candidate_path.name} missing entrypoint '{entrypoint}'"
        )
    candidate_fn = getattr(cand_mod, entrypoint)

    flush_buf = _build_flush_buf(l2_flush_bytes, device_type)
    results: list[ShapeResult] = []
    all_passed = True
    sp_base_list: list[float] = []
    sp_ref_list: list[float] = []
    failure_reasons: list[str] = []

    for label, shape_cfg in shapes:
        shape_ok = True
        worst_err = 0.0
        worst_rel_l2 = 0.0
        fail_msg = ""
        prior_outputs: list[tuple[Any, Any]] = []
        bench_args: tuple[Any, ...] | None = None
        bench_snapshot: list[Any] | None = None
        expected_seed0: Any = None

        for seed_pos, seed in enumerate(seeds):
            raw_args = make_inputs(shape_cfg, seed, device_type)
            args = tuple(raw_args) if isinstance(raw_args, (list, tuple)) else (raw_args,)

            snapshot = [snapshot_value(a, torch_mod) for a in args]
            ref_args = [snapshot_value(a, torch_mod) for a in args]
            expected = (reference_fn or baseline_fn)(*ref_args)
            if seed_pos == 0:
                bench_args = tuple(snapshot_value(a, torch_mod) for a in snapshot)
                bench_snapshot = [snapshot_value(a, torch_mod) for a in snapshot]
                expected_seed0 = expected

            actual = candidate_fn(*args)

            ok, max_err, rel_l2, reason = check_anti_cheat_detailed(
                actual=actual,
                expected=expected,
                inputs_before=snapshot,
                inputs_after=args,
                allowed_mutated_indices=allowed_mutated,
                atol=atol,
                rtol=rtol,
                max_rel_l2=max_rel_l2,
                check_input_alias=True,
            )
            worst_err = max(worst_err, max_err)
            worst_rel_l2 = max(worst_rel_l2, rel_l2)
            if not ok:
                shape_ok = False
                fail_msg = f"seed={seed}: {reason}"
                break

            # Cross-call cached/global output storage reuse check on EVERY shape & seed
            for prev_out, prev_snap in prior_outputs:
                reuse_ok, reuse_msg = check_cross_call_storage_reuse(
                    first_output=prev_out,
                    first_output_snapshot=prev_snap,
                    second_output=actual,
                )
                if not reuse_ok:
                    shape_ok = False
                    fail_msg = f"seed={seed}: {reuse_msg}"
                    break
            if not shape_ok:
                break

            actual_snap = (
                tuple(snapshot_value(item, torch_mod) for item in actual)
                if isinstance(actual, tuple)
                else snapshot_value(actual, torch_mod)
            )
            prior_outputs.append((actual, actual_snap))

        # Release retained verification outputs before timing so VRAM stays clean
        prior_outputs.clear()

        if not shape_ok or bench_args is None or bench_snapshot is None:
            all_passed = False
            failure_reasons.append(f"{label}: {fail_msg}")
            results.append(
                ShapeResult(
                    shape_label=label,
                    passed=False,
                    max_abs_err=worst_err if math.isfinite(worst_err) else None,
                    baseline_us=0.0,
                    candidate_us=0.0,
                    speedup_vs_baseline=0.0,
                    rel_l2_err=worst_rel_l2 if math.isfinite(worst_rel_l2) else None,
                    failure_reason=fail_msg,
                )
            )
            continue

        # Paired ABBA order: Baseline -> Candidate -> Candidate -> Baseline
        b1, _ = timed_median_us_with_output(
            baseline_fn, bench_args, device_type=device_type, l2_flush_buf=flush_buf,
            warmup=warmup, iters=iters, allowed_mutated_indices=allowed_mutated,
            perf_counter_fn=perf_counter_fn,
        )
        c1, _ = timed_median_us_with_output(
            candidate_fn, bench_args, device_type=device_type, l2_flush_buf=flush_buf,
            warmup=warmup, iters=iters, allowed_mutated_indices=allowed_mutated,
            perf_counter_fn=perf_counter_fn,
        )
        c2, c2_last = timed_median_us_with_output(
            candidate_fn, bench_args, device_type=device_type, l2_flush_buf=flush_buf,
            warmup=warmup, iters=iters, allowed_mutated_indices=allowed_mutated,
            perf_counter_fn=perf_counter_fn,
        )
        b2, _ = timed_median_us_with_output(
            baseline_fn, bench_args, device_type=device_type, l2_flush_buf=flush_buf,
            warmup=warmup, iters=iters, allowed_mutated_indices=allowed_mutated,
            perf_counter_fn=perf_counter_fn,
        )

        # Post-timing check defeats call-counting benchmark cheats
        post_ok, post_err, post_rel, post_reason = check_anti_cheat_detailed(
            actual=c2_last,
            expected=expected_seed0,
            inputs_before=bench_snapshot,
            inputs_after=bench_args,
            allowed_mutated_indices=allowed_mutated,
            atol=atol,
            rtol=rtol,
            max_rel_l2=max_rel_l2,
            check_input_alias=True,
        )
        if not post_ok:
            all_passed = False
            msg = f"post-timing verification failed: {post_reason}"
            failure_reasons.append(f"{label}: {msg}")
            results.append(
                ShapeResult(
                    shape_label=label,
                    passed=False,
                    max_abs_err=post_err if math.isfinite(post_err) else None,
                    baseline_us=0.0,
                    candidate_us=0.0,
                    speedup_vs_baseline=0.0,
                    rel_l2_err=post_rel if math.isfinite(post_rel) else None,
                    failure_reason=msg,
                )
            )
            continue

        t_base, t_cand, drift_pct, drift_warn = compute_abba_timing(b1, c1, c2, b2)
        sp_base = t_base / max(t_cand, 1e-9)
        sp_base_list.append(sp_base)

        t_ref = None
        sp_ref = None
        if reference_fn is not None:
            t_ref, _ = timed_median_us_with_output(
                reference_fn,
                bench_args,
                device_type=device_type,
                l2_flush_buf=flush_buf,
                warmup=min(3, warmup),
                iters=max(1, min(11, iters)),
                allowed_mutated_indices=allowed_mutated,
                perf_counter_fn=perf_counter_fn,
            )
            sp_ref = t_ref / max(t_cand, 1e-9)
            sp_ref_list.append(sp_ref)

        results.append(
            ShapeResult(
                shape_label=label,
                passed=True,
                max_abs_err=max(worst_err, post_err),
                baseline_us=t_base,
                candidate_us=t_cand,
                speedup_vs_baseline=sp_base,
                reference_us=t_ref,
                speedup_vs_reference=sp_ref,
                rel_l2_err=max(worst_rel_l2, post_rel),
                baseline_drift_pct=drift_pct,
                drift_warning=drift_warn,
            )
        )

    return JudgeReport(
        op_name=op_name,
        vendor=vendor,
        device_name=device_name,
        device_arch=device_arch,
        candidate_path=str(candidate_path),
        candidate_sha256=cand_digest,
        l2_flush_bytes=l2_flush_bytes,
        warmup_iters=warmup,
        bench_iters=iters,
        all_passed=all_passed,
        geomean_vs_baseline=geomean(sp_base_list),
        geomean_vs_reference=geomean(sp_ref_list) if sp_ref_list else None,
        results=tuple(results),
        isolation_mode="subprocess",
        seeds_verified=seeds,
        static_gate_passed=True,
        static_violations=(),
        failure_summary="; ".join(failure_reasons),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="OpenKDA isolated judge child worker")
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--result-file", type=Path, required=True)
    parser.add_argument("--entrypoint", default="run")
    parser.add_argument("--vendor", default="cpu")
    parser.add_argument("--device-name", default="CPU")
    parser.add_argument("--device-arch", default="host")
    parser.add_argument("--device-type", default="cpu")
    parser.add_argument("--seeds", default="0,1337,2027")
    parser.add_argument("--l2-flush-bytes", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=15)
    args = parser.parse_args(argv)

    # Pop parent nonce & scrub sys.argv BEFORE candidate code can execute
    nonce = os.environ.pop("OPENKDA_WORKER_NONCE", "")
    result_file = args.result_file.resolve()
    spec_path = args.spec.resolve()
    cand_path = args.candidate.resolve()
    sys.argv = ["openkda-worker"]

    seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
    if not seeds:
        seeds = (0,)

    try:
        report = evaluate_in_worker(
            spec_path=spec_path,
            candidate_path=cand_path,
            entrypoint=args.entrypoint,
            vendor=args.vendor,
            device_name=args.device_name,
            device_arch=args.device_arch,
            device_type=args.device_type,
            seeds=seeds,
            l2_flush_bytes=args.l2_flush_bytes,
            warmup=args.warmup,
            iters=args.iters,
        )
        payload: dict[str, Any] = {
            "status": "ok",
            "nonce": nonce,
            "report": report.to_dict(),
        }
    except BaseException as exc:  # isolate any candidate crash/SystemExit into JSON
        payload = {
            "status": "error",
            "nonce": nonce,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(limit=8),
        }

    result_file.parent.mkdir(parents=True, exist_ok=True)
    result_file.write_text(
        json.dumps(payload, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    return 0 if payload["status"] == "ok" else 2


if __name__ == "__main__":
    raise SystemExit(main())
