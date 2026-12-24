# Copyright 2026 OpenKDA Contributors
# SPDX-License-Identifier: Apache-2.0

"""Anti-reward-hacking isolated verifier & paired ABBA benchmarker for OpenKDA."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence


@dataclass(frozen=True)
class ShapeResult:
    """Verified accuracy & paired ABBA timing for one concrete workload shape."""

    shape_label: str
    passed: bool
    max_abs_err: float
    baseline_us: float
    candidate_us: float
    speedup_vs_baseline: float
    reference_us: float | None = None
    speedup_vs_reference: float | None = None
    failure_reason: str = ""


@dataclass(frozen=True)
class JudgeReport:
    """Tamper-evident benchmark ledger emitted by OpenKDA isolated judge."""

    op_name: str
    vendor: str
    device_name: str
    device_arch: str
    candidate_path: str
    candidate_sha256: str
    l2_flush_bytes: int
    warmup_iters: int
    bench_iters: int
    all_passed: bool
    geomean_vs_baseline: float
    geomean_vs_reference: float | None
    results: tuple[ShapeResult, ...] = field(default_factory=tuple)

    def to_json(self) -> str:
        return json.dumps(dataclasses.asdict(self), indent=2, ensure_ascii=False)

    def append_jsonl(self, ledger_path: Path) -> None:
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with ledger_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(dataclasses.asdict(self), ensure_ascii=False) + "\n")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def geomean(values: Sequence[float]) -> float:
    positive = [v for v in values if v > 0.0]
    if not positive:
        return 0.0
    return math.exp(sum(math.log(v) for v in positive) / len(positive))


def check_anti_cheat_and_accuracy(
    *,
    actual: Any,
    expected: Any,
    inputs_before: Sequence[Any],
    inputs_after: Sequence[Any],
    allowed_mutated_indices: Sequence[int] = (),
    atol: float = 1e-2,
    rtol: float = 1e-2,
) -> tuple[bool, float, str]:
    """Verify numerical accuracy, finite outputs, and zero unexpected input mutation."""
    import torch

    mutated = set(allowed_mutated_indices)
    for idx, (before, after) in enumerate(zip(inputs_before, inputs_after)):
        if idx in mutated:
            continue
        if isinstance(before, torch.Tensor) and isinstance(after, torch.Tensor):
            if not torch.equal(before, after):
                return False, float("inf"), f"anti-cheat violation: read-only input[{idx}] mutated"

    actual_list = actual if isinstance(actual, (tuple, list)) else (actual,)
    expected_list = expected if isinstance(expected, (tuple, list)) else (expected,)
    if len(actual_list) != len(expected_list):
        return False, float("inf"), f"output arity mismatch: {len(actual_list)} != {len(expected_list)}"

    worst_err = 0.0
    for idx, (a, e) in enumerate(zip(actual_list, expected_list)):
        if not isinstance(e, torch.Tensor):
            continue
        if not isinstance(a, torch.Tensor):
            return False, float("inf"), f"output[{idx}] is not a Tensor"
        if a.shape != e.shape:
            return False, float("inf"), f"output[{idx}] shape mismatch: {tuple(a.shape)} != {tuple(e.shape)}"
        af = a.float()
        ef = e.float()
        if not torch.isfinite(af).all():
            return False, float("inf"), f"output[{idx}] contains NaN or Inf"
        err = (af - ef).abs().max().item() if af.numel() > 0 else 0.0
        worst_err = max(worst_err, err)
        try:
            torch.testing.assert_close(af, ef, atol=atol, rtol=rtol)
        except AssertionError as exc:
            return False, worst_err, str(exc).splitlines()[0]
    return True, worst_err, ""


def _timed_median_us(
    fn: Callable[..., Any],
    args: Sequence[Any],
    *,
    device_type: str,
    l2_flush_buf: Any | None,
    warmup: int,
    iters: int,
) -> float:
    """Measure synchronized median latency in microseconds with optional L2 flush."""
    import torch

    for _ in range(warmup):
        fn(*args)
    if device_type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
        times_us: list[float] = []
        for _ in range(iters):
            if l2_flush_buf is not None:
                l2_flush_buf.zero_()
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            fn(*args)
            e.record()
            torch.cuda.synchronize()
            times_us.append(s.elapsed_time(e) * 1000.0)
        times_us.sort()
        return times_us[len(times_us) // 2]

    # CPU fallback path for local dry-runs / unit tests
    times_us = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn(*args)
        times_us.append((time.perf_counter() - t0) * 1e6)
    times_us.sort()
    return times_us[len(times_us) // 2]


def run_abba_judge(
    *,
    op_name: str,
    vendor: str,
    device_name: str,
    device_arch: str,
    device_type: str,
    candidate_path: Path,
    candidate_fn: Callable[..., Any],
    baseline_fn: Callable[..., Any],
    reference_fn: Callable[..., Any] | None,
    cases: Sequence[tuple[str, Sequence[Any]]],
    l2_flush_bytes: int = 0,
    warmup: int = 10,
    iters: int = 31,
    atol: float = 1e-2,
    rtol: float = 1e-2,
    allowed_mutated_indices: Sequence[int] = (),
) -> JudgeReport:
    """Run anti-cheat accuracy checks + paired ABBA benchmarking across all shapes."""
    import torch

    flush_buf = None
    if l2_flush_bytes > 0 and device_type == "cuda" and torch.cuda.is_available():
        flush_buf = torch.empty(l2_flush_bytes // 4, dtype=torch.int32, device="cuda")

    results: list[ShapeResult] = []
    all_passed = True
    sp_base_list: list[float] = []
    sp_ref_list: list[float] = []

    for label, args in cases:
        snapshot = [a.clone() if isinstance(a, torch.Tensor) else a for a in args]
        expected = (reference_fn or baseline_fn)(*args)
        actual = candidate_fn(*args)
        ok, max_err, reason = check_anti_cheat_and_accuracy(
            actual=actual,
            expected=expected,
            inputs_before=snapshot,
            inputs_after=args,
            allowed_mutated_indices=allowed_mutated_indices,
            atol=atol,
            rtol=rtol,
        )
        if not ok:
            all_passed = False
            results.append(
                ShapeResult(
                    shape_label=label,
                    passed=False,
                    max_abs_err=max_err,
                    baseline_us=0.0,
                    candidate_us=0.0,
                    speedup_vs_baseline=0.0,
                    failure_reason=reason,
                )
            )
            continue

        # Paired ABBA order: Baseline -> Candidate -> Candidate -> Baseline
        b1 = _timed_median_us(baseline_fn, args, device_type=device_type, l2_flush_buf=flush_buf, warmup=warmup, iters=iters)
        c1 = _timed_median_us(candidate_fn, args, device_type=device_type, l2_flush_buf=flush_buf, warmup=warmup, iters=iters)
        c2 = _timed_median_us(candidate_fn, args, device_type=device_type, l2_flush_buf=flush_buf, warmup=warmup, iters=iters)
        b2 = _timed_median_us(baseline_fn, args, device_type=device_type, l2_flush_buf=flush_buf, warmup=warmup, iters=iters)
        t_base = 0.5 * (b1 + b2)
        t_cand = 0.5 * (c1 + c2)
        sp_base = t_base / max(t_cand, 1e-9)
        sp_base_list.append(sp_base)

        t_ref = None
        sp_ref = None
        if reference_fn is not None:
            t_ref = _timed_median_us(reference_fn, args, device_type=device_type, l2_flush_buf=flush_buf, warmup=min(3, warmup), iters=min(11, iters))
            sp_ref = t_ref / max(t_cand, 1e-9)
            sp_ref_list.append(sp_ref)

        results.append(
            ShapeResult(
                shape_label=label,
                passed=True,
                max_abs_err=max_err,
                baseline_us=t_base,
                candidate_us=t_cand,
                speedup_vs_baseline=sp_base,
                reference_us=t_ref,
                speedup_vs_reference=sp_ref,
            )
        )

    return JudgeReport(
        op_name=op_name,
        vendor=vendor,
        device_name=device_name,
        device_arch=device_arch,
        candidate_path=str(candidate_path),
        candidate_sha256=sha256_file(candidate_path) if candidate_path.exists() else "",
        l2_flush_bytes=l2_flush_bytes,
        warmup_iters=warmup,
        bench_iters=iters,
        all_passed=all_passed,
        geomean_vs_baseline=geomean(sp_base_list),
        geomean_vs_reference=geomean(sp_ref_list) if sp_ref_list else None,
        results=tuple(results),
    )
