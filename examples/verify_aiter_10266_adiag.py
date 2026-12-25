#!/usr/bin/env python3
# Copyright 2026 OpenKDA Contributors
# SPDX-License-Identifier: Apache-2.0

"""3-Way Precision & Latency Verification for ROCm/aiter#10266 (Issue #10083).

Compares three FlashKDA Triton segmented-scan formulations head-to-head on
AMD CDNA3 (MI308X / MI300X, gfx942) -- plus a deterministic ``--cpu-dry-run``
algebraic verifier for local pre-flight testing:

  1. ``raw_bf16`` (``ROCm/aiter@origin/main``):
       Stores raw ``A_seg`` in ``bf16``; ``h <- bf16(A_seg) @ bf16(h) + b_seg``.
       Fails slow decay (``A_seg ~ I`` rounds to ``I`` in bf16).
  2. ``a_minus_i`` (``ROCm/aiter#10266`` @ ``029c2ae``, matching merged ``#9838``):
       Stores ``A_seg - I`` in ``bf16``; ``h <- tl.dot(bf16(A_seg - I), bf16(h), acc=h) + b_seg``.
       Fixes slow decay, but Copilot (#discussion_r5053226182) noted that under
       extreme strong decay with ``b_seg = 0`` (e.g. ``A_seg = 2^-10``, ``h0 = 1.0``
       or non-bf16 ``h0 = 1003.0``), ``bf16(A_seg - I) = -1`` leaves ``h - bf16(h)``.
  3. ``fp32_a_diag`` (Candidate upgrade -- ready if maintainers prefer FP32 diagonal):
       Stores exact fp32 diagonal ``A_diag`` (``[num_segs, H, K]``, only 512 B/seg/head
       = 0.78% of ``A_seg``) and zero-diagonal ``bf16`` ``A_offdiag``;
       ``h <- tl.dot(bf16(A_offdiag), bf16(h), acc=h * A_diag[:, None]) + b_seg``.
       Preserves full fp32 accuracy on BOTH slow decay AND extreme strong decay
       with non-bf16 initial states (0.0 residual for diagonal operators).

Timing strictly pre-allocates and pre-formats inputs OUTSIDE the GPU event window
and uses paired ABBA (B1 -> C1 -> C2 -> B2) with 512 MB cold-MALL flushing so only
the raw Triton segmented-scan kernel launch is timed. Emits strict RFC 8259 JSON.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

import torch


def _fp64_reference_scan(
    A_fp32: torch.Tensor,
    b_fp32: torch.Tensor,
    h0_fp32: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP64 recurrence across segments: h_{s+1} = A_s @ h_s + b_s."""
    num_segs, H, K, _ = A_fp32.shape
    V = b_fp32.shape[-1]
    h = h0_fp32.to(torch.float64).clone()  # [H, K, V]
    h_in = torch.empty((num_segs, H, K, V), dtype=torch.float64, device=A_fp32.device)
    for s in range(num_segs):
        h_in[s] = h
        h = torch.matmul(A_fp32[s].to(torch.float64), h) + b_fp32[s].to(torch.float64)
    return h_in, h


def _prepare_mode_tensors(
    mode: str,
    A_fp32: torch.Tensor,
    b_fp32: torch.Tensor,
    h0_fp32: torch.Tensor,
) -> dict[str, Any]:
    """Pre-format A_store / A_diag / output buffers once OUTSIDE GPU timing."""
    num_segs, H, K, _ = A_fp32.shape
    V = b_fp32.shape[-1]
    assert K == 128, f"FlashKDA scan kernel requires K=128, got {K}"
    eye = torch.eye(K, dtype=torch.float32, device=A_fp32.device).view(1, 1, K, K)

    mode_id = {"raw_bf16": 0, "a_minus_i": 1, "fp32_a_diag": 2}[mode]
    if mode == "raw_bf16":
        A_store = A_fp32.to(torch.bfloat16).contiguous()
        A_diag = torch.empty((1,), dtype=torch.float32, device=A_fp32.device)
    elif mode == "a_minus_i":
        A_store = (A_fp32 - eye).to(torch.bfloat16).contiguous()
        A_diag = torch.empty((1,), dtype=torch.float32, device=A_fp32.device)
    else:
        A_diag = torch.diagonal(A_fp32, dim1=-2, dim2=-1).contiguous()
        A_store = torch.where(eye.bool(), torch.zeros_like(A_fp32), A_fp32).to(
            torch.bfloat16
        ).contiguous()

    return {
        "mode": mode,
        "mode_id": mode_id,
        "A_store": A_store,
        "A_diag": A_diag,
        "b_c": b_fp32.contiguous(),
        "h0_c": h0_fp32.contiguous(),
        "h_in": torch.empty((num_segs, H, K, V), dtype=torch.float32, device=A_fp32.device),
        "h_final": torch.empty((H, K, V), dtype=torch.float32, device=A_fp32.device),
        "num_segs": num_segs,
        "H": H,
        "K": K,
        "V": V,
    }


def _simulate_mode_cpu(
    mode: str,
    A_fp32: torch.Tensor,
    b_fp32: torch.Tensor,
    h0_fp32: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact bit-equivalent PyTorch simulation of all 3 Triton scan modes (for CPU dry-run)."""
    prep = _prepare_mode_tensors(mode, A_fp32, b_fp32, h0_fp32)
    A_store = prep["A_store"]
    A_diag = prep["A_diag"]
    b_c = prep["b_c"]
    h = prep["h0_c"].to(torch.float32).clone()
    h_in = prep["h_in"]
    for s in range(prep["num_segs"]):
        h_in[s] = h
        h_bf = h.to(torch.bfloat16)
        prod = torch.matmul(A_store[s].float(), h_bf.float())
        if mode == "raw_bf16":
            h = prod + b_c[s]
        elif mode == "a_minus_i":
            h = (h + prod) + b_c[s]
        else:
            h = (h * A_diag[s].unsqueeze(-1) + prod) + b_c[s]
    return h_in, h


def _build_triton_scan_kernels() -> dict[str, Any]:
    """Define the 3 exact Triton segmented scan kernels matching ROCm/aiter flash_kda.py."""
    import triton
    import triton.language as tl

    @triton.jit
    def _seg_scan_3way_kernel(
        A_seg,
        A_diag,
        b_seg,
        h_in,
        h_final,
        h0,
        num_segs,
        H: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BV: tl.constexpr,
        MODE: tl.constexpr,  # 0=raw_bf16, 1=a_minus_i, 2=fp32_a_diag
    ):
        i_v = tl.program_id(0).to(tl.int64)
        i_h = tl.program_id(1).to(tl.int64)

        o_k1 = tl.arange(0, 64)
        o_k2 = 64 + tl.arange(0, 64)
        o_v = i_v * BV + tl.arange(0, BV)
        m_v = o_v < V

        base0 = i_h * K * V + o_v[None, :]
        b_h1 = tl.load(h0 + base0 + o_k1[:, None] * V, mask=m_v[None, :], other=0.0).to(tl.float32)
        b_h2 = tl.load(h0 + base0 + o_k2[:, None] * V, mask=m_v[None, :], other=0.0).to(tl.float32)

        for s in range(num_segs):
            hb = (s * H + i_h) * K * V + o_v[None, :]
            tl.store(h_in + hb + o_k1[:, None] * V, b_h1, mask=m_v[None, :])
            tl.store(h_in + hb + o_k2[:, None] * V, b_h2, mask=m_v[None, :])

            ab = (s * H + i_h) * K * K
            b_A11 = tl.load(A_seg + ab + o_k1[:, None] * K + o_k1[None, :])
            b_A12 = tl.load(A_seg + ab + o_k1[:, None] * K + o_k2[None, :])
            b_A21 = tl.load(A_seg + ab + o_k2[:, None] * K + o_k1[None, :])
            b_A22 = tl.load(A_seg + ab + o_k2[:, None] * K + o_k2[None, :])

            b_h1_bf = b_h1.to(tl.bfloat16)
            b_h2_bf = b_h2.to(tl.bfloat16)

            # Chain second tl.dot into the same accumulator tile (1x VGPR pressure)
            if MODE == 0:
                b_n1 = tl.dot(b_A11, b_h1_bf)
                b_n1 = tl.dot(b_A12, b_h2_bf, acc=b_n1)
                b_n2 = tl.dot(b_A21, b_h1_bf)
                b_n2 = tl.dot(b_A22, b_h2_bf, acc=b_n2)
            elif MODE == 1:
                b_n1 = tl.dot(b_A11, b_h1_bf, acc=b_h1)
                b_n1 = tl.dot(b_A12, b_h2_bf, acc=b_n1)
                b_n2 = tl.dot(b_A21, b_h1_bf, acc=b_h2)
                b_n2 = tl.dot(b_A22, b_h2_bf, acc=b_n2)
            else:
                db = (s * H + i_h) * K
                b_d1 = tl.load(A_diag + db + o_k1).to(tl.float32)
                b_d2 = tl.load(A_diag + db + o_k2).to(tl.float32)
                b_n1 = tl.dot(b_A11, b_h1_bf, acc=b_h1 * b_d1[:, None])
                b_n1 = tl.dot(b_A12, b_h2_bf, acc=b_n1)
                b_n2 = tl.dot(b_A21, b_h1_bf, acc=b_h2 * b_d2[:, None])
                b_n2 = tl.dot(b_A22, b_h2_bf, acc=b_n2)

            b_h1 = b_n1 + tl.load(b_seg + hb + o_k1[:, None] * V, mask=m_v[None, :], other=0.0)
            b_h2 = b_n2 + tl.load(b_seg + hb + o_k2[:, None] * V, mask=m_v[None, :], other=0.0)

        tl.store(h_final + base0 + o_k1[:, None] * V, b_h1, mask=m_v[None, :])
        tl.store(h_final + base0 + o_k2[:, None] * V, b_h2, mask=m_v[None, :])

    def launch_prepared(prep: dict[str, Any], *, bv: int = 16, num_warps: int = 4) -> Any:
        return _seg_scan_3way_kernel[(triton.cdiv(prep["V"], bv), prep["H"])](
            prep["A_store"],
            prep["A_diag"],
            prep["b_c"],
            prep["h_in"],
            prep["h_final"],
            prep["h0_c"],
            prep["num_segs"],
            H=prep["H"],
            K=prep["K"],
            V=prep["V"],
            BV=bv,
            MODE=prep["mode_id"],
            num_warps=num_warps,
        )

    return {"launch": launch_prepared}


def _make_regimes(device: str, seed: int = 0) -> list[dict[str, Any]]:
    """Build 5 precision test regimes covering slow decay, Copilot strong decay, and mixed KDA."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    H, K, V = 2, 128, 128
    eye = torch.eye(K, dtype=torch.float32).view(1, 1, K, K)

    def _to_dev(t: torch.Tensor) -> torch.Tensor:
        return t.to(device=device, dtype=torch.float32).contiguous()

    regimes: list[dict[str, Any]] = []

    num_segs = 16
    diag_slow = 1.0 - (2.0**-11) * (0.5 + torch.rand(num_segs, H, K, generator=gen))
    regimes.append(
        {
            "name": "slow_decay_16seg_issue10083",
            "description": "Slowly decaying diagonal within 2^-11 of 1.0 across 16 segments",
            "A": _to_dev(torch.diag_embed(diag_slow)),
            "b": _to_dev(torch.zeros(num_segs, H, K, V)),
            "h0": _to_dev(torch.randn(H, K, V, generator=gen)),
        }
    )

    regimes.append(
        {
            "name": "copilot_strong_decay_2m10_h1",
            "description": "Copilot #r5053226182: A_seg = 2^-10 * I, b_seg = 0, h0 = 1.0",
            "A": _to_dev(eye.repeat(1, H, 1, 1) * (2.0**-10)),
            "b": _to_dev(torch.zeros(1, H, K, V)),
            "h0": _to_dev(torch.ones(H, K, V)),
        }
    )

    regimes.append(
        {
            "name": "copilot_zero_decay_non_bf16_h1003",
            "description": "Copilot #r5053226182: A_seg = 0, b_seg = 0, non-bf16 fp32 h0 = 1003.0",
            "A": _to_dev(torch.zeros(1, H, K, K)),
            "b": _to_dev(torch.zeros(1, H, K, V)),
            "h0": _to_dev(torch.full((H, K, V), 1003.0)),
        }
    )

    regimes.append(
        {
            "name": "copilot_strong_decay_2m10_h1003",
            "description": "Copilot #r5053226182: A_seg = 2^-10 * I, b_seg = 0, h0 = 1003.0",
            "A": _to_dev(eye.repeat(1, H, 1, 1) * (2.0**-10)),
            "b": _to_dev(torch.zeros(1, H, K, V)),
            "h0": _to_dev(torch.full((H, K, V), 1003.0)),
        }
    )

    n_mix = 12
    slow_mask = (torch.arange(K) < K // 2).view(1, 1, K)
    diag_mix = torch.where(
        slow_mask,
        1.0 - (2.0**-11) * torch.rand(n_mix, H, K, generator=gen),
        0.05 * torch.rand(n_mix, H, K, generator=gen),
    )
    off = torch.randn(n_mix, H, K, K, generator=gen) * 0.015
    off = torch.where(eye.bool(), torch.zeros_like(off), off)
    regimes.append(
        {
            "name": "mixed_dense_kda_12seg",
            "description": "Mixed slow (1-2^-11) + fast (0.05) channels, dense off-diag, non-zero b_seg",
            "A": _to_dev(torch.diag_embed(diag_mix) + off),
            "b": _to_dev(torch.randn(n_mix, H, K, V, generator=gen) * 0.1),
            "h0": _to_dev(torch.randn(H, K, V, generator=gen) * 1.5 + 0.003125),
        }
    )
    return regimes


def _error_metrics(actual: torch.Tensor, expected: torch.Tensor) -> dict[str, float]:
    diff = (actual.to(torch.float64) - expected.to(torch.float64)).abs()
    max_abs = float(diff.max().item())
    ref_norm = float(expected.to(torch.float64).norm().item())
    diff_norm = float(diff.norm().item())
    rel_l2 = float(diff_norm / ref_norm) if ref_norm > 0.0 else diff_norm
    return {
        "max_abs_err": max_abs,
        "rel_l2_err": rel_l2,
        "ref_norm": ref_norm,
    }


def _time_prepared_us(
    launcher: Any,
    prep: dict[str, Any],
    *,
    warmup: int,
    iters: int,
    flush_buf: Any,
) -> tuple[list[float], Any]:
    compiled = launcher(prep)
    for _ in range(warmup):
        launcher(prep)
    torch.cuda.synchronize()
    samples_us: list[float] = []
    for _ in range(iters):
        if flush_buf is not None:
            flush_buf.zero_()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        launcher(prep)
        e.record()
        torch.cuda.synchronize()
        samples_us.append(float(s.elapsed_time(e) * 1000.0))
    return samples_us, compiled


def _bench_scan_latency(
    launcher: Any,
    *,
    num_segs: int,
    H: int,
    warmup: int,
    iters: int,
    flush_bytes: int,
) -> dict[str, Any]:
    """Time ONLY the raw Triton scan kernel (pre-formatted inputs, paired ABBA)."""
    K = V = 128
    A = torch.randn(num_segs, H, K, K, device="cuda", dtype=torch.float32) * 0.02 + torch.eye(
        K, device="cuda", dtype=torch.float32
    ).view(1, 1, K, K)
    b = torch.randn(num_segs, H, K, V, device="cuda", dtype=torch.float32) * 0.1
    h0 = torch.randn(H, K, V, device="cuda", dtype=torch.float32)
    flush_buf = (
        torch.empty(flush_bytes // 4, dtype=torch.int32, device="cuda")
        if flush_bytes > 0
        else None
    )

    preps = {
        mode: _prepare_mode_tensors(mode, A, b, h0)
        for mode in ("raw_bf16", "a_minus_i", "fp32_a_diag")
    }

    # Reference raw_bf16 timing + paired ABBA (a_minus_i vs fp32_a_diag)
    raw_samples, raw_comp = _time_prepared_us(
        launcher, preps["raw_bf16"], warmup=warmup, iters=iters, flush_buf=flush_buf
    )
    ami_b1, ami_comp = _time_prepared_us(
        launcher, preps["a_minus_i"], warmup=warmup, iters=iters, flush_buf=flush_buf
    )
    ad_c1, ad_comp = _time_prepared_us(
        launcher, preps["fp32_a_diag"], warmup=warmup, iters=iters, flush_buf=flush_buf
    )
    ad_c2, _ = _time_prepared_us(
        launcher, preps["fp32_a_diag"], warmup=max(1, warmup // 2), iters=iters, flush_buf=flush_buf
    )
    ami_b2, _ = _time_prepared_us(
        launcher, preps["a_minus_i"], warmup=max(1, warmup // 2), iters=iters, flush_buf=flush_buf
    )

    m_ami = 0.5 * (statistics.median(ami_b1) + statistics.median(ami_b2))
    m_ad = 0.5 * (statistics.median(ad_c1) + statistics.median(ad_c2))
    ratio = (m_ad / m_ami) if m_ami > 0.0 else None

    def _meta_dict(samples: list[float], med_us: float, comp: Any) -> dict[str, Any]:
        meta = getattr(comp, "metadata", None)
        return {
            "median_us": med_us,
            "min_us": min(samples),
            "shared_bytes": getattr(meta, "shared", None),
            "n_regs": getattr(comp, "n_regs", None),
            "n_spills": getattr(comp, "n_spills", None),
        }

    return {
        "raw_bf16": _meta_dict(raw_samples, statistics.median(raw_samples), raw_comp),
        "a_minus_i": _meta_dict(ami_b1 + ami_b2, m_ami, ami_comp),
        "fp32_a_diag": _meta_dict(ad_c1 + ad_c2, m_ad, ad_comp),
        "adiag_vs_a_minus_i_ratio": ratio,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="3-Way Precision & Latency Verifier for ROCm/aiter#10266 (raw vs A-I vs fp32 A_diag)"
    )
    parser.add_argument("--cpu-dry-run", action="store_true", help="Run algebraic simulation on CPU")
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--iters", type=int, default=25)
    parser.add_argument("--flush-mb", type=int, default=512)
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("aiter_10266_adiag_comparison.json"),
    )
    args = parser.parse_args(argv)

    use_gpu = (not args.cpu_dry_run) and torch.cuda.is_available()
    device = "cuda" if use_gpu else "cpu"
    triton_kernels = _build_triton_scan_kernels() if use_gpu else None

    regimes = _make_regimes(device=device, seed=0)
    precision_rows: list[dict[str, Any]] = []

    print(f"=== ROCm/aiter#10266 3-Way Scan Verifier (device={device}) ===")
    for reg in regimes:
        _, ref_final = _fp64_reference_scan(reg["A"], reg["b"], reg["h0"])
        row: dict[str, Any] = {
            "regime": reg["name"],
            "description": reg["description"],
            "modes": {},
        }
        for mode in ("raw_bf16", "a_minus_i", "fp32_a_diag"):
            if use_gpu and triton_kernels is not None:
                prep = _prepare_mode_tensors(mode, reg["A"], reg["b"], reg["h0"])
                triton_kernels["launch"](prep)
                torch.cuda.synchronize()
                h_final = prep["h_final"]
            else:
                _, h_final = _simulate_mode_cpu(mode, reg["A"], reg["b"], reg["h0"])
            row["modes"][mode] = _error_metrics(h_final, ref_final)

        precision_rows.append(row)
        r0 = row["modes"]["raw_bf16"]
        r1 = row["modes"]["a_minus_i"]
        r2 = row["modes"]["fp32_a_diag"]
        print(
            f"  {reg['name']:<34} | "
            f"raw_bf16 max={r0['max_abs_err']:.3e} rel={r0['rel_l2_err']:.2e} | "
            f"a_minus_i max={r1['max_abs_err']:.3e} rel={r1['rel_l2_err']:.2e} | "
            f"fp32_a_diag max={r2['max_abs_err']:.3e} rel={r2['rel_l2_err']:.2e}"
        )

    latency_bench = None
    if use_gpu and triton_kernels is not None:
        latency_bench = _bench_scan_latency(
            triton_kernels["launch"],
            num_segs=16,
            H=16,
            warmup=args.warmup,
            iters=args.iters,
            flush_bytes=args.flush_mb * 1024 * 1024,
        )
        ratio = latency_bench["adiag_vs_a_minus_i_ratio"]
        ratio_s = f"{ratio:.3f}x" if ratio is not None else "n/a"
        print(
            f"\n=== gfx942 Kernel-Only Scan Latency (16 segs, H=16, {args.flush_mb} MB cold-MALL ABBA) ===\n"
            f"  raw_bf16={latency_bench['raw_bf16']['median_us']:.1f}us (shared={latency_bench['raw_bf16']['shared_bytes']})\n"
            f"  a_minus_i={latency_bench['a_minus_i']['median_us']:.1f}us (shared={latency_bench['a_minus_i']['shared_bytes']})\n"
            f"  fp32_a_diag={latency_bench['fp32_a_diag']['median_us']:.1f}us (shared={latency_bench['fp32_a_diag']['shared_bytes']}, ratio={ratio_s})"
        )

    slow_row = next(r for r in precision_rows if r["regime"] == "slow_decay_16seg_issue10083")
    c1_row = next(r for r in precision_rows if r["regime"] == "copilot_strong_decay_2m10_h1")
    c2_row = next(r for r in precision_rows if r["regime"] == "copilot_zero_decay_non_bf16_h1003")
    c3_row = next(r for r in precision_rows if r["regime"] == "copilot_strong_decay_2m10_h1003")
    mix_row = next(r for r in precision_rows if r["regime"] == "mixed_dense_kda_12seg")

    assertions = {
        "raw_bf16_fails_slow_decay": slow_row["modes"]["raw_bf16"]["rel_l2_err"] > 5e-3,
        "a_minus_i_fixes_slow_decay": slow_row["modes"]["a_minus_i"]["rel_l2_err"] < 1e-4,
        "a_minus_i_reproduces_copilot_2m10_drop": c1_row["modes"]["a_minus_i"]["rel_l2_err"] > 0.99,
        "a_minus_i_reproduces_copilot_h1003_residual": abs(c2_row["modes"]["a_minus_i"]["max_abs_err"] - 1.0) < 1e-5,
        "fp32_a_diag_passes_slow_decay": slow_row["modes"]["fp32_a_diag"]["rel_l2_err"] < 1e-6,
        "fp32_a_diag_passes_copilot_2m10": c1_row["modes"]["fp32_a_diag"]["max_abs_err"] < 1e-8,
        "fp32_a_diag_passes_copilot_h1003_zero": c2_row["modes"]["fp32_a_diag"]["max_abs_err"] == 0.0,
        "fp32_a_diag_passes_copilot_h1003_2m10": c3_row["modes"]["fp32_a_diag"]["max_abs_err"] < 1e-5,
        "fp32_a_diag_passes_mixed_dense": mix_row["modes"]["fp32_a_diag"]["rel_l2_err"] < 1e-2,
    }

    payload = {
        "schema_version": "aiter.10266.adiag_3way.v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": device,
        "torch_version": torch.__version__,
        "hip_version": getattr(torch.version, "hip", None),
        "assertions": assertions,
        "all_assertions_passed": all(assertions.values()),
        "precision": precision_rows,
        "latency_bench": latency_bench,
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"\nAll assertions passed: {payload['all_assertions_passed']} -> {args.out_json}")
    return 0 if payload["all_assertions_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
