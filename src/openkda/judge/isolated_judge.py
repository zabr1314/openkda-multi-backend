# Copyright 2026 OpenKDA Contributors
# SPDX-License-Identifier: Apache-2.0

"""Anti-reward-hacking verifier & paired ABBA benchmarker for OpenKDA."""

from __future__ import annotations

import array
import copy
import dataclasses
import fcntl
import hashlib
import json
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DRIFT_WARN_THRESHOLD = 0.10


def _sanitize_json_value(obj: Any) -> Any:
    """Convert non-finite floats (Inf/NaN) to None so emitted JSON is strict RFC 8259."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_value(v) for v in obj]
    return obj


@dataclass(frozen=True)
class ShapeResult:
    """Verified accuracy & paired ABBA timing for one concrete workload shape."""

    shape_label: str
    passed: bool
    max_abs_err: float | None
    baseline_us: float
    candidate_us: float
    speedup_vs_baseline: float
    reference_us: float | None = None
    speedup_vs_reference: float | None = None
    rel_l2_err: float | None = 0.0
    baseline_drift_pct: float = 0.0
    drift_warning: bool = False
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
    isolation_mode: str = "in_process"
    seeds_verified: tuple[int, ...] = (0,)
    static_gate_passed: bool = True
    static_violations: tuple[str, ...] = ()
    failure_summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return _sanitize_json_value(dataclasses.asdict(self))

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False, allow_nan=False)

    def append_jsonl(self, ledger_path: Path) -> None:
        """Append report atomically under a POSIX flock sidecar lock."""
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = ledger_path.with_suffix(ledger_path.suffix + ".lock")
        payload = json.dumps(self.to_dict(), ensure_ascii=False, allow_nan=False) + "\n"
        with lock_path.open("a+", encoding="utf-8") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                with ledger_path.open("a", encoding="utf-8") as fh:
                    fh.write(payload)
                    fh.flush()
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def geomean(values: Sequence[float]) -> float:
    positive = [v for v in values if v > 0.0 and math.isfinite(v)]
    if not positive:
        return 0.0
    return math.exp(sum(math.log(v) for v in positive) / len(positive))


def _maybe_torch() -> Any | None:
    try:
        import torch

        return torch
    except ImportError:
        return None


def _is_torch_tensor(obj: Any, torch_mod: Any | None) -> bool:
    return torch_mod is not None and isinstance(obj, torch_mod.Tensor)


def _tensor_storage_ptr(obj: Any, torch_mod: Any | None) -> int | None:
    if _is_torch_tensor(obj, torch_mod):
        try:
            ptr = int(obj.untyped_storage().data_ptr())
            return ptr if ptr != 0 else None
        except (AttributeError, RuntimeError):
            try:
                ptr = int(obj.data_ptr())
                return ptr if ptr != 0 else None
            except (AttributeError, RuntimeError):
                return None
    if isinstance(obj, (list, array.array, bytearray)):
        return id(obj)
    return None


def snapshot_value(obj: Any, torch_mod: Any | None = None) -> Any:
    """Create a deep, independent snapshot of tensors or nested Python containers."""
    if torch_mod is None:
        torch_mod = _maybe_torch()
    if _is_torch_tensor(obj, torch_mod):
        return obj.detach().clone()
    if isinstance(obj, array.array):
        return array.array(obj.typecode, obj)
    if isinstance(obj, bytearray):
        return bytearray(obj)
    if isinstance(obj, tuple):
        return tuple(snapshot_value(item, torch_mod) for item in obj)
    if isinstance(obj, list):
        return [snapshot_value(item, torch_mod) for item in obj]
    if isinstance(obj, dict):
        return {k: snapshot_value(v, torch_mod) for k, v in obj.items()}
    return copy.deepcopy(obj)


def _flatten_numeric(obj: Any) -> list[float]:
    if isinstance(obj, bool):
        raise TypeError("bool is not a numeric buffer")
    if isinstance(obj, (int, float)):
        return [float(obj)]
    if isinstance(obj, array.array):
        return [float(v) for v in obj]
    if isinstance(obj, (list, tuple)):
        out: list[float] = []
        for item in obj:
            out.extend(_flatten_numeric(item))
        return out
    raise TypeError(f"Unsupported numeric buffer type: {type(obj).__name__}")


def _py_shape(obj: Any) -> tuple[int, ...]:
    if isinstance(obj, (list, tuple)):
        if not obj:
            return (0,)
        return (len(obj), *_py_shape(obj[0])) if isinstance(obj[0], (list, tuple)) else (len(obj),)
    if isinstance(obj, array.array):
        return (len(obj),)
    return ()


def values_equal(a: Any, b: Any, torch_mod: Any | None = None) -> bool:
    """Recursive exact bit/value equality check safe for nested PyTorch Tensors."""
    if torch_mod is None:
        torch_mod = _maybe_torch()
    if _is_torch_tensor(a, torch_mod) and _is_torch_tensor(b, torch_mod):
        return bool(torch_mod.equal(a, b))
    if isinstance(a, tuple) and isinstance(b, tuple):
        return len(a) == len(b) and all(values_equal(x, y, torch_mod) for x, y in zip(a, b))
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(values_equal(x, y, torch_mod) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(values_equal(a[k], b[k], torch_mod) for k in a)
    if type(a) is not type(b):
        return False
    return bool(a == b)


def _collect_storage_ptrs(obj: Any, torch_mod: Any | None, out: set[int]) -> None:
    ptr = _tensor_storage_ptr(obj, torch_mod)
    if ptr is not None:
        out.add(ptr)
    if isinstance(obj, (tuple, list)):
        for item in obj:
            _collect_storage_ptrs(item, torch_mod, out)
    elif isinstance(obj, dict):
        for item in obj.values():
            _collect_storage_ptrs(item, torch_mod, out)


def check_anti_cheat_and_accuracy(
    *,
    actual: Any,
    expected: Any,
    inputs_before: Sequence[Any],
    inputs_after: Sequence[Any],
    allowed_mutated_indices: Sequence[int] = (),
    atol: float = 1e-2,
    rtol: float = 1e-2,
    max_rel_l2: float = 0.25,
    check_input_alias: bool = True,
) -> tuple[bool, float, str]:
    """Verify numerical accuracy, finite outputs, rel-L2, no mutation, and no input aliasing."""
    ok, max_err, _rel_l2, reason = check_anti_cheat_detailed(
        actual=actual,
        expected=expected,
        inputs_before=inputs_before,
        inputs_after=inputs_after,
        allowed_mutated_indices=allowed_mutated_indices,
        atol=atol,
        rtol=rtol,
        max_rel_l2=max_rel_l2,
        check_input_alias=check_input_alias,
    )
    return ok, max_err, reason


def check_anti_cheat_detailed(
    *,
    actual: Any,
    expected: Any,
    inputs_before: Sequence[Any],
    inputs_after: Sequence[Any],
    allowed_mutated_indices: Sequence[int] = (),
    atol: float = 1e-2,
    rtol: float = 1e-2,
    max_rel_l2: float = 0.25,
    check_input_alias: bool = True,
) -> tuple[bool, float, float, str]:
    """Extended anti-cheat verification returning (passed, max_abs_err, rel_l2, reason)."""
    torch_mod = _maybe_torch()
    mutated = set(allowed_mutated_indices)

    # 1. Read-only input mutation check
    input_ptrs: set[int] = set()
    for idx, (before, after) in enumerate(zip(inputs_before, inputs_after)):
        if idx in mutated:
            continue
        if not values_equal(before, after, torch_mod):
            return (
                False,
                float("inf"),
                float("inf"),
                f"anti-cheat violation: read-only input[{idx}] mutated",
            )
        _collect_storage_ptrs(after, torch_mod, input_ptrs)

    actual_list = actual if isinstance(actual, tuple) else (actual,)
    expected_list = expected if isinstance(expected, tuple) else (expected,)
    if len(actual_list) != len(expected_list):
        return (
            False,
            float("inf"),
            float("inf"),
            f"output arity mismatch: {len(actual_list)} != {len(expected_list)}",
        )

    worst_err = 0.0
    worst_rel_l2 = 0.0

    for idx, (a, e) in enumerate(zip(actual_list, expected_list)):
        # 2. Input-alias / zero-copy view cheat check
        if check_input_alias:
            out_ptrs: set[int] = set()
            _collect_storage_ptrs(a, torch_mod, out_ptrs)
            if out_ptrs & input_ptrs:
                return (
                    False,
                    float("inf"),
                    float("inf"),
                    f"anti-cheat violation: output[{idx}] aliases read-only input storage",
                )

        if _is_torch_tensor(e, torch_mod):
            if not _is_torch_tensor(a, torch_mod):
                return False, float("inf"), float("inf"), f"output[{idx}] is not a Tensor"
            if type(a) is not torch_mod.Tensor:
                return (
                    False,
                    float("inf"),
                    float("inf"),
                    f"anti-cheat violation: output[{idx}] is Tensor subclass {type(a).__name__}",
                )
            if a.shape != e.shape:
                return (
                    False,
                    float("inf"),
                    float("inf"),
                    f"output[{idx}] shape mismatch: {tuple(a.shape)} != {tuple(e.shape)}",
                )
            if a.dtype != e.dtype:
                return (
                    False,
                    float("inf"),
                    float("inf"),
                    f"output[{idx}] dtype mismatch: {a.dtype} != {e.dtype}",
                )
            if a.device != e.device:
                return (
                    False,
                    float("inf"),
                    float("inf"),
                    f"output[{idx}] device mismatch: {a.device} != {e.device}",
                )
            if a.layout != torch_mod.strided:
                return (
                    False,
                    float("inf"),
                    float("inf"),
                    f"output[{idx}] non-strided layout {a.layout}",
                )
            if torch_mod.is_complex(e):
                af = a.to(torch_mod.complex64)
                ef = e.to(torch_mod.complex64)
                finite_ok = bool(
                    torch_mod.isfinite(af.real).all() and torch_mod.isfinite(af.imag).all()
                )
            else:
                af = a.float()
                ef = e.float()
                finite_ok = bool(torch_mod.isfinite(af).all())
            if not finite_ok:
                return False, float("inf"), float("inf"), f"output[{idx}] contains NaN or Inf"
            diff = af - ef
            err = float(diff.abs().max().item()) if af.numel() > 0 else 0.0
            worst_err = max(worst_err, err)
            ref_norm = float(torch_mod.linalg.vector_norm(ef).item()) if ef.numel() > 0 else 0.0
            if ref_norm > 1e-6:
                rel_l2 = float(torch_mod.linalg.vector_norm(diff).item()) / ref_norm
                worst_rel_l2 = max(worst_rel_l2, rel_l2)
                if rel_l2 > max_rel_l2:
                    return (
                        False,
                        worst_err,
                        worst_rel_l2,
                        f"anti-cheat degeneracy: output[{idx}] rel_l2={rel_l2:.4f} > {max_rel_l2}",
                    )
            try:
                torch_mod.testing.assert_close(af, ef, atol=atol, rtol=rtol)
            except AssertionError as exc:
                return False, worst_err, worst_rel_l2, str(exc).splitlines()[0]
        elif isinstance(e, (list, array.array, int, float)) and not isinstance(e, bool):
            try:
                if _py_shape(a) != _py_shape(e):
                    return (
                        False,
                        float("inf"),
                        float("inf"),
                        f"output[{idx}] shape mismatch: {_py_shape(a)} != {_py_shape(e)}",
                    )
                af_vals = _flatten_numeric(a)
                ef_vals = _flatten_numeric(e)
            except TypeError as exc:
                return False, float("inf"), float("inf"), f"output[{idx}] type error: {exc}"
            if len(af_vals) != len(ef_vals):
                return (
                    False,
                    float("inf"),
                    float("inf"),
                    f"output[{idx}] length mismatch: {len(af_vals)} != {len(ef_vals)}",
                )
            sq_diff = 0.0
            sq_ref = 0.0
            for av, ev in zip(af_vals, ef_vals):
                if not math.isfinite(av):
                    return False, float("inf"), float("inf"), f"output[{idx}] contains NaN or Inf"
                d = abs(av - ev)
                worst_err = max(worst_err, d)
                sq_diff += d * d
                sq_ref += ev * ev
            ref_norm = math.sqrt(sq_ref)
            if ref_norm > 1e-6:
                rel_l2 = math.sqrt(sq_diff) / ref_norm
                worst_rel_l2 = max(worst_rel_l2, rel_l2)
                if rel_l2 > max_rel_l2:
                    return (
                        False,
                        worst_err,
                        worst_rel_l2,
                        f"anti-cheat degeneracy: output[{idx}] rel_l2={rel_l2:.4f} > {max_rel_l2}",
                    )
            for av, ev in zip(af_vals, ef_vals):
                if abs(av - ev) > atol + rtol * abs(ev):
                    return (
                        False,
                        worst_err,
                        worst_rel_l2,
                        f"output[{idx}] tolerance exceeded: max_abs_err={worst_err:.3e} (atol={atol}, rtol={rtol})",
                    )
        else:
            if not values_equal(a, e, torch_mod):
                return (
                    False,
                    float("inf"),
                    float("inf"),
                    f"output[{idx}] mismatch for unsupported/exact type {type(e).__name__}",
                )

    return True, worst_err, worst_rel_l2, ""


def check_cross_call_storage_reuse(
    *,
    first_output: Any,
    first_output_snapshot: Any,
    second_output: Any,
) -> tuple[bool, str]:
    """Detect cached/global output buffer reuse across consecutive candidate calls."""
    torch_mod = _maybe_torch()
    out1 = first_output if isinstance(first_output, tuple) else (first_output,)
    snap1 = first_output_snapshot if isinstance(first_output_snapshot, tuple) else (first_output_snapshot,)
    out2 = second_output if isinstance(second_output, tuple) else (second_output,)

    ptrs1: set[int] = set()
    for item in out1:
        _collect_storage_ptrs(item, torch_mod, ptrs1)
    for idx, item in enumerate(out2):
        ptrs2: set[int] = set()
        _collect_storage_ptrs(item, torch_mod, ptrs2)
        if ptrs2 & ptrs1:
            return (
                False,
                f"anti-cheat violation: output[{idx}] reuses cached output storage across calls",
            )
    for idx, (orig, snap) in enumerate(zip(out1, snap1)):
        if not values_equal(orig, snap, torch_mod):
            return (
                False,
                f"anti-cheat violation: prior output[{idx}] was overwritten by a subsequent call",
            )
    return True, ""


def timed_median_us_with_output(
    fn: Callable[..., Any],
    args: Sequence[Any],
    *,
    device_type: str,
    l2_flush_buf: Any | None,
    warmup: int,
    iters: int,
    allowed_mutated_indices: Sequence[int] = (),
    perf_counter_fn: Callable[[], float] = time.perf_counter,
) -> tuple[float, Any]:
    """Measure synchronized median latency in us and return (median_us, last_output)."""
    if iters < 1:
        raise ValueError(f"iters must be >= 1, got {iters}")
    torch_mod = _maybe_torch()
    has_mut = bool(allowed_mutated_indices)
    clean_snapshot = [snapshot_value(a, torch_mod) for a in args] if has_mut else None

    def _fresh_args() -> Sequence[Any]:
        if not has_mut or clean_snapshot is None:
            return args
        return tuple(snapshot_value(a, torch_mod) for a in clean_snapshot)

    last_out: Any = None
    for _ in range(max(0, warmup)):
        last_out = fn(*_fresh_args())

    if (
        torch_mod is not None
        and device_type == "cuda"
        and torch_mod.cuda.is_available()
    ):
        torch_mod.cuda.synchronize()
        times_us: list[float] = []
        for _ in range(iters):
            call_args = _fresh_args()
            if l2_flush_buf is not None:
                l2_flush_buf.zero_()
            s = torch_mod.cuda.Event(enable_timing=True)
            e = torch_mod.cuda.Event(enable_timing=True)
            s.record()
            last_out = fn(*call_args)
            e.record()
            torch_mod.cuda.synchronize()
            times_us.append(s.elapsed_time(e) * 1000.0)
        times_us.sort()
        return times_us[len(times_us) // 2], last_out

    if (
        torch_mod is not None
        and device_type == "npu"
        and hasattr(torch_mod, "npu")
        and torch_mod.npu.is_available()
    ):
        torch_mod.npu.synchronize()
        times_us = []
        for _ in range(iters):
            call_args = _fresh_args()
            if l2_flush_buf is not None:
                l2_flush_buf.zero_()
            s = torch_mod.npu.Event(enable_timing=True)
            e = torch_mod.npu.Event(enable_timing=True)
            s.record()
            last_out = fn(*call_args)
            e.record()
            torch_mod.npu.synchronize()
            times_us.append(s.elapsed_time(e) * 1000.0)
        times_us.sort()
        return times_us[len(times_us) // 2], last_out

    times_us = []
    for _ in range(iters):
        call_args = _fresh_args()
        t0 = perf_counter_fn()
        last_out = fn(*call_args)
        times_us.append((perf_counter_fn() - t0) * 1e6)
    times_us.sort()
    return times_us[len(times_us) // 2], last_out


def _timed_median_us(
    fn: Callable[..., Any],
    args: Sequence[Any],
    *,
    device_type: str,
    l2_flush_buf: Any | None,
    warmup: int,
    iters: int,
) -> float:
    med, _ = timed_median_us_with_output(
        fn,
        args,
        device_type=device_type,
        l2_flush_buf=l2_flush_buf,
        warmup=warmup,
        iters=iters,
    )
    return med


def compute_abba_timing(
    b1: float, c1: float, c2: float, b2: float
) -> tuple[float, float, float, bool]:
    """Combine paired ABBA medians with a 10% baseline thermal-drift guard."""
    b_lo = min(b1, b2)
    b_hi = max(b1, b2)
    drift_pct = ((b_hi / b_lo) - 1.0) if b_lo >= 1.0 else 0.0
    drift_warn = drift_pct > DRIFT_WARN_THRESHOLD
    t_base = b_lo if drift_warn else 0.5 * (b1 + b2)
    t_cand = 0.5 * (c1 + c2)
    return t_base, t_cand, drift_pct, drift_warn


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
    max_rel_l2: float = 0.25,
    allowed_mutated_indices: Sequence[int] = (),
) -> JudgeReport:
    """Run anti-cheat accuracy checks + paired ABBA benchmarking across all shapes."""
    if not cases:
        raise ValueError("cases must contain at least one workload shape")
    torch_mod = _maybe_torch()

    flush_buf = None
    if l2_flush_bytes > 0 and torch_mod is not None:
        if device_type == "cuda" and torch_mod.cuda.is_available():
            flush_buf = torch_mod.empty(l2_flush_bytes // 4, dtype=torch_mod.int32, device="cuda")
        elif device_type == "npu" and hasattr(torch_mod, "npu") and torch_mod.npu.is_available():
            flush_buf = torch_mod.empty(l2_flush_bytes // 4, dtype=torch_mod.int32, device="npu")

    results: list[ShapeResult] = []
    all_passed = True
    sp_base_list: list[float] = []
    sp_ref_list: list[float] = []

    for label, args in cases:
        snapshot = [snapshot_value(a, torch_mod) for a in args]
        ref_args = [snapshot_value(a, torch_mod) for a in args]
        expected = (reference_fn or baseline_fn)(*ref_args)
        actual = candidate_fn(*args)
        ok, max_err, rel_l2, reason = check_anti_cheat_detailed(
            actual=actual,
            expected=expected,
            inputs_before=snapshot,
            inputs_after=args,
            allowed_mutated_indices=allowed_mutated_indices,
            atol=atol,
            rtol=rtol,
            max_rel_l2=max_rel_l2,
        )
        if not ok:
            all_passed = False
            results.append(
                ShapeResult(
                    shape_label=label,
                    passed=False,
                    max_abs_err=max_err if math.isfinite(max_err) else None,
                    baseline_us=0.0,
                    candidate_us=0.0,
                    speedup_vs_baseline=0.0,
                    rel_l2_err=rel_l2 if math.isfinite(rel_l2) else None,
                    failure_reason=reason,
                )
            )
            continue

        # Paired ABBA order: Baseline -> Candidate -> Candidate -> Baseline
        bench_args = tuple(snapshot_value(a, torch_mod) for a in snapshot)
        b1, _ = timed_median_us_with_output(
            baseline_fn, bench_args, device_type=device_type, l2_flush_buf=flush_buf,
            warmup=warmup, iters=iters, allowed_mutated_indices=allowed_mutated_indices,
        )
        c1, _ = timed_median_us_with_output(
            candidate_fn, bench_args, device_type=device_type, l2_flush_buf=flush_buf,
            warmup=warmup, iters=iters, allowed_mutated_indices=allowed_mutated_indices,
        )
        c2, c2_last = timed_median_us_with_output(
            candidate_fn, bench_args, device_type=device_type, l2_flush_buf=flush_buf,
            warmup=warmup, iters=iters, allowed_mutated_indices=allowed_mutated_indices,
        )
        b2, _ = timed_median_us_with_output(
            baseline_fn, bench_args, device_type=device_type, l2_flush_buf=flush_buf,
            warmup=warmup, iters=iters, allowed_mutated_indices=allowed_mutated_indices,
        )

        # Post-timing check defeats call-counting benchmark cheats
        post_ok, post_err, post_rel, post_reason = check_anti_cheat_detailed(
            actual=c2_last,
            expected=expected,
            inputs_before=snapshot,
            inputs_after=bench_args,
            allowed_mutated_indices=allowed_mutated_indices,
            atol=atol,
            rtol=rtol,
            max_rel_l2=max_rel_l2,
        )
        if not post_ok:
            all_passed = False
            results.append(
                ShapeResult(
                    shape_label=label,
                    passed=False,
                    max_abs_err=post_err if math.isfinite(post_err) else None,
                    baseline_us=0.0,
                    candidate_us=0.0,
                    speedup_vs_baseline=0.0,
                    rel_l2_err=post_rel if math.isfinite(post_rel) else None,
                    failure_reason=f"post-timing verification failed: {post_reason}",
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
                allowed_mutated_indices=allowed_mutated_indices,
            )
            sp_ref = t_ref / max(t_cand, 1e-9)
            sp_ref_list.append(sp_ref)

        results.append(
            ShapeResult(
                shape_label=label,
                passed=True,
                max_abs_err=max(max_err, post_err),
                baseline_us=t_base,
                candidate_us=t_cand,
                speedup_vs_baseline=sp_base,
                reference_us=t_ref,
                speedup_vs_reference=sp_ref,
                rel_l2_err=max(rel_l2, post_rel),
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
        candidate_sha256=sha256_file(candidate_path) if candidate_path.exists() else "",
        l2_flush_bytes=l2_flush_bytes,
        warmup_iters=warmup,
        bench_iters=iters,
        all_passed=all_passed,
        geomean_vs_baseline=geomean(sp_base_list),
        geomean_vs_reference=geomean(sp_ref_list) if sp_ref_list else None,
        results=tuple(results),
    )
