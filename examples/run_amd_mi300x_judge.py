# Copyright 2026 OpenKDA Contributors
# SPDX-License-Identifier: Apache-2.0

"""Run OpenKDA's anti-cheat isolated judge live on AMD ROCm (MI300X / Strix Halo / R9700).

Validates:
1. Zero-pynvml auto-detection via `AMDROCmBackend` (`amd-smi`/`rocm-smi`/HIP).
2. Live CDNA3/RDNA GEMM & HBM bandwidth roofline measurement.
3. Cold-MALL/L2 paired ABBA verification + read-only input mutation guard on
   SGLang-style linear-attention / KDA-GDN kernels (`kda_l2norm_fwd` and
   `fused_gdn_gating`), emitting `evidence/amd_mi300x_ledger.jsonl`.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import math
from pathlib import Path

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from openkda import AMDROCmBackend, detect_backend
from openkda.judge import run_abba_judge


# ---------------------------------------------------------------------------
# Kernel 1: KDA L2-Norm Forward (Hot decode/prefill kernel in Kimi Linear / SGLang)
# ---------------------------------------------------------------------------
def l2norm_ref(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt((xf * xf).sum(dim=-1, keepdim=True) + eps)).to(x.dtype)


@triton.jit
def _l2norm_generic_kernel(
    x_ptr, y_ptr, N, D: tl.constexpr, BLOCK_D: tl.constexpr, eps
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    x = tl.load(x_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) + eps)
    tl.store(y_ptr + row * D + offs, x * rstd, mask=mask)


@triton.jit
def _l2norm_rocm_vec_kernel(
    x_ptr,
    y_ptr,
    N,
    D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    EVEN_D: tl.constexpr,
    eps,
):
    pid = tl.program_id(0)
    rows = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    cols = tl.arange(0, BLOCK_D)
    row_mask = rows < N
    offs = rows[:, None] * D + cols[None, :]
    if EVEN_D:
        x = tl.load(x_ptr + offs, mask=row_mask[:, None], other=0.0).to(tl.float32)
    else:
        col_mask = cols < D
        x = tl.load(
            x_ptr + offs, mask=row_mask[:, None] & col_mask[None, :], other=0.0
        ).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=1) + eps)
    y = x * rstd[:, None]
    if EVEN_D:
        tl.store(y_ptr + offs, y, mask=row_mask[:, None])
    else:
        col_mask = cols < D
        tl.store(y_ptr + offs, y, mask=row_mask[:, None] & col_mask[None, :])


def l2norm_generic(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    orig_shape = x.shape
    x2 = x.reshape(-1, orig_shape[-1]).contiguous()
    N, D = x2.shape
    y = torch.empty_like(x2)
    bd = triton.next_power_of_2(D)
    _l2norm_generic_kernel[(N,)](x2, y, N, D=D, BLOCK_D=bd, eps=eps, num_warps=4)
    return y.reshape(orig_shape)


def l2norm_rocm_tuned(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    orig_shape = x.shape
    x2 = x.reshape(-1, orig_shape[-1]).contiguous()
    N, D = x2.shape
    y = torch.empty_like(x2)
    bd = triton.next_power_of_2(D)
    # Multi-row Wave64 coalesced tiling amortizes program launch across 304 CUs on MI300X
    bn = 16 if bd <= 128 else 8
    grid = (triton.cdiv(N, bn),)
    _l2norm_rocm_vec_kernel[grid](
        x2,
        y,
        N,
        D=D,
        BLOCK_N=bn,
        BLOCK_D=bd,
        EVEN_D=(bd == D),
        eps=eps,
        num_warps=4,
    )
    return y.reshape(orig_shape)


# ---------------------------------------------------------------------------
# Kernel 2: Fused GDN Gating (Gated DeltaNet / Qwen3.5 / Qwen4 hot path)
# ---------------------------------------------------------------------------
def fused_gdn_gating_ref(
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    beta: float = 1.0,
    threshold: float = 20.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    g = -A_log.float().exp() * F.softplus(
        a.float() + dt_bias.float(), beta=beta, threshold=threshold
    )
    beta_out = torch.sigmoid(b.float())
    return g, beta_out


@triton.jit
def _gdn_gating_generic_kernel(
    g_ptr,
    beta_ptr,
    A_log_ptr,
    a_ptr,
    b_ptr,
    dt_bias_ptr,
    num_tokens,
    num_heads,
    beta,
    threshold,
    BLOCK_E: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_E + tl.arange(0, BLOCK_E)
    total = num_tokens * num_heads
    mask = offs < total
    h = offs % num_heads
    a_log = tl.load(A_log_ptr + h, mask=mask, other=0.0).to(tl.float32)
    dt_b = tl.load(dt_bias_ptr + h, mask=mask, other=0.0).to(tl.float32)
    a_val = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    b_val = tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    x = a_val + dt_b
    bx = beta * x
    sp = tl.where(bx <= threshold, (1.0 / beta) * tl.log(1.0 + tl.exp(bx)), x)
    g = -tl.exp(a_log) * sp
    bt = tl.sigmoid(b_val)
    tl.store(g_ptr + offs, g, mask=mask)
    tl.store(beta_ptr + offs, bt, mask=mask)


@triton.jit
def _gdn_gating_rocm_2d_kernel(
    g_ptr,
    beta_ptr,
    A_log_ptr,
    a_ptr,
    b_ptr,
    dt_bias_ptr,
    num_tokens,
    num_heads: tl.constexpr,
    beta,
    threshold,
    BLOCK_T: tl.constexpr,
    BLOCK_H: tl.constexpr,
    EVEN_H: tl.constexpr,
):
    """2-D tiled kernel: loads A_log/dt_bias and computes -exp(A_log) ONCE per tile."""
    pid_t = tl.program_id(0)
    t_offs = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    h_offs = tl.arange(0, BLOCK_H)
    t_mask = t_offs < num_tokens
    if EVEN_H:
        a_log = tl.load(A_log_ptr + h_offs).to(tl.float32)
        dt_b = tl.load(dt_bias_ptr + h_offs).to(tl.float32)
        offs = t_offs[:, None] * num_heads + h_offs[None, :]
        a_val = tl.load(a_ptr + offs, mask=t_mask[:, None], other=0.0).to(tl.float32)
        b_val = tl.load(b_ptr + offs, mask=t_mask[:, None], other=0.0).to(tl.float32)
    else:
        h_mask = h_offs < num_heads
        a_log = tl.load(A_log_ptr + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        dt_b = tl.load(dt_bias_ptr + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        offs = t_offs[:, None] * num_heads + h_offs[None, :]
        mask = t_mask[:, None] & h_mask[None, :]
        a_val = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        b_val = tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    neg_exp_a = -tl.exp(a_log)
    x = a_val + dt_b[None, :]
    bx = beta * x
    sp = tl.where(bx <= threshold, (1.0 / beta) * tl.log(1.0 + tl.exp(bx)), x)
    g = neg_exp_a[None, :] * sp
    bt = tl.sigmoid(b_val)

    if EVEN_H:
        tl.store(g_ptr + offs, g, mask=t_mask[:, None])
        tl.store(beta_ptr + offs, bt, mask=t_mask[:, None])
    else:
        mask = t_mask[:, None] & (h_offs < num_heads)[None, :]
        tl.store(g_ptr + offs, g, mask=mask)
        tl.store(beta_ptr + offs, bt, mask=mask)


def fused_gdn_gating_generic(A_log, a, b, dt_bias, beta=1.0, threshold=20.0):
    T, H = a.shape
    g = torch.empty((T, H), device=a.device, dtype=torch.float32)
    bt = torch.empty((T, H), device=a.device, dtype=torch.float32)
    grid = (triton.cdiv(T * H, 256),)
    _gdn_gating_generic_kernel[grid](
        g, bt, A_log, a, b, dt_bias, T, H, beta, threshold, BLOCK_E=256, num_warps=4
    )
    return g, bt


def fused_gdn_gating_rocm(A_log, a, b, dt_bias, beta=1.0, threshold=20.0):
    T, H = a.shape
    g = torch.empty((T, H), device=a.device, dtype=torch.float32)
    bt = torch.empty((T, H), device=a.device, dtype=torch.float32)
    bh = max(16, triton.next_power_of_2(H))
    block_t = 32 if bh <= 64 else 16
    grid = (triton.cdiv(T, block_t),)
    _gdn_gating_rocm_2d_kernel[grid](
        g,
        bt,
        A_log,
        a,
        b,
        dt_bias,
        T,
        num_heads=H,
        beta=beta,
        threshold=threshold,
        BLOCK_T=block_t,
        BLOCK_H=bh,
        EVEN_H=(bh == H),
        num_warps=4,
    )
    return g, bt


def measure_rooflines():
    print("\n=== AMD MI300X Live Roofline Check ===")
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
        print(f"  GEMM {str(dt).split('.')[-1]:<8}: {ms*1000:8.1f} us -> {flops/(ms*1e9):6.1f} TFLOPS")

    # HBM3 streaming bandwidth test (512 MB read + 512 MB write = 1 GB)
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
    print(f"  HBM3 Copy (1 GB RW): {ms*1000:6.1f} us -> {gb_s:6.1f} GB/s")


def main() -> int:
    parser = argparse.ArgumentParser(description="OpenKDA live AMD ROCm judge")
    parser.add_argument(
        "--ledger",
        type=Path,
        default=Path("evidence/amd_mi300x_ledger.jsonl"),
    )
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--iters", type=int, default=21)
    args = parser.parse_args()

    backend = detect_backend()
    if not isinstance(backend, AMDROCmBackend):
        raise RuntimeError(
            f"Expected AMDROCmBackend on ROCm host, got {type(backend).__name__}"
        )

    dev = backend.select_least_loaded()
    flush_bytes = backend.l2_flush_bytes(dev)
    prof = backend.profiler_plan("trace")
    print(
        f"[OpenKDA] Detected {backend.vendor} | {dev.name} ({dev.arch}) | "
        f"{dev.total_memory_mb} MiB | CUs={dev.compute_units} | wave={dev.wave_size} | "
        f"hip={getattr(torch.version, 'hip', 'n/a')} | triton={triton.__version__} | "
        f"profiler={prof.tool} | L2_flush={flush_bytes // (1024 * 1024)} MB"
    )

    measure_rooflines()

    if args.ledger.exists():
        args.ledger.unlink()

    g = torch.Generator(device="cuda").manual_seed(0)
    this_file = Path(__file__).resolve()

    # Workload 1: KDA L2-Norm Forward
    l2_cases = []
    for T, H, D in [
        (128, 32, 128),
        (2048, 32, 128),
        (16384, 32, 128),
        (65536, 32, 128),
        (16384, 16, 96),
    ]:
        x = torch.randn(T, H, D, generator=g, device="cuda", dtype=torch.bfloat16)
        l2_cases.append((f"T={T}_H={H}_D={D}_bf16", (x,)))

    rep_l2 = run_abba_judge(
        op_name="kda_l2norm_fwd",
        vendor=backend.vendor,
        device_name=dev.name,
        device_arch=dev.arch,
        device_type=backend.torch_device_type,
        candidate_path=this_file,
        candidate_fn=l2norm_rocm_tuned,
        baseline_fn=l2norm_generic,
        reference_fn=l2norm_ref,
        cases=l2_cases,
        l2_flush_bytes=flush_bytes,
        warmup=args.warmup,
        iters=args.iters,
        atol=1e-2,
        rtol=1e-2,
    )
    rep_l2 = replace(rep_l2, candidate_path="openkda-multi-backend/examples/run_amd_mi300x_judge.py")
    rep_l2.append_jsonl(args.ledger)

    # Workload 2: Fused GDN Gating
    gdn_cases = []
    for T, H in [(128, 32), (2048, 32), (16384, 32), (65536, 32), (32768, 64), (16384, 48)]:
        A_log = torch.randn(H, generator=g, device="cuda", dtype=torch.float32) * 0.5
        a = torch.randn(T, H, generator=g, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(T, H, generator=g, device="cuda", dtype=torch.bfloat16)
        dt_bias = torch.randn(H, generator=g, device="cuda", dtype=torch.float32) * 0.1
        gdn_cases.append((f"T={T}_H={H}_bf16", (A_log, a, b, dt_bias)))

    rep_gdn = run_abba_judge(
        op_name="fused_gdn_gating",
        vendor=backend.vendor,
        device_name=dev.name,
        device_arch=dev.arch,
        device_type=backend.torch_device_type,
        candidate_path=this_file,
        candidate_fn=fused_gdn_gating_rocm,
        baseline_fn=fused_gdn_gating_generic,
        reference_fn=fused_gdn_gating_ref,
        cases=gdn_cases,
        l2_flush_bytes=flush_bytes,
        warmup=args.warmup,
        iters=args.iters,
        atol=1e-3,
        rtol=1e-3,
    )
    rep_gdn = replace(rep_gdn, candidate_path="openkda-multi-backend/examples/run_amd_mi300x_judge.py")
    rep_gdn.append_jsonl(args.ledger)

    all_ok = True
    for rep in (rep_l2, rep_gdn):
        print(f"\n=== OpenKDA Judge (AMD ROCm): {rep.op_name} (passed={rep.all_passed}) ===")
        print(
            f"Geomean vs Generic: {rep.geomean_vs_baseline:.2f}x | "
            f"Geomean vs Torch Ref: {rep.geomean_vs_reference or 0.0:.2f}x"
        )
        for r in rep.results:
            ref_str = (
                f"{r.speedup_vs_reference:6.2f}x"
                if r.speedup_vs_reference is not None
                else "   n/a"
            )
            print(
                f"  {r.shape_label:<22} | pass={str(r.passed):<5} | err={r.max_abs_err:.2e} | "
                f"base={r.baseline_us:7.1f}us | cand={r.candidate_us:7.1f}us | "
                f"vsBase={r.speedup_vs_baseline:5.2f}x | vsRef={ref_str}"
            )
        all_ok = all_ok and rep.all_passed

    print(f"\n[OpenKDA] AMD ROCm ledger written to {args.ledger}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
