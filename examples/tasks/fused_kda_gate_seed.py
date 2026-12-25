# Copyright 2026 OpenKDA Contributors
# SPDX-License-Identifier: Apache-2.0

"""Seed pure-Triton Fused KDA Decay Gate kernel (Wave64/Wave32 & int64-safe)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_kda_gate_kernel(
    g_ptr,
    a_log_ptr,
    dt_bias_ptr,
    out_ptr,
    n_tokens,
    H: tl.constexpr,
    K: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_K: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)

    offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
    offs_k = tl.arange(0, BLOCK_K)
    mask_t = offs_t < n_tokens

    # Load per-head A_log once per CTA and per-(H, K) dt_bias once per CTA
    a_val = -tl.exp(tl.load(a_log_ptr + pid_h).to(tl.float32))
    bias_ptrs = dt_bias_ptr + pid_h * K + offs_k
    if EVEN_K:
        b_bias = tl.load(bias_ptrs).to(tl.float32)
    else:
        mask_k = offs_k < K
        b_bias = tl.load(bias_ptrs, mask=mask_k, other=0.0).to(tl.float32)

    base_offs = (offs_t * H + pid_h)[:, None] * K + offs_k[None, :]
    if EVEN_K:
        x = tl.load(g_ptr + base_offs, mask=mask_t[:, None], other=0.0).to(tl.float32)
    else:
        mask_k = offs_k < K
        x = tl.load(
            g_ptr + base_offs, mask=mask_t[:, None] & mask_k[None, :], other=0.0
        ).to(tl.float32)

    x = x + b_bias[None, :]
    # Exact PyTorch F.softplus(x, beta=1.0, threshold=20.0) with small-x tail accuracy
    sp = tl.where(
        x > 20.0,
        x,
        tl.where(x < -16.0, tl.exp(x), tl.log(1.0 + tl.exp(tl.where(x > 20.0, 0.0, x)))),
    )
    out = a_val * sp

    if EVEN_K:
        tl.store(out_ptr + base_offs, out, mask=mask_t[:, None])
    else:
        mask_k = offs_k < K
        tl.store(out_ptr + base_offs, out, mask=mask_t[:, None] & mask_k[None, :])


def run(
    g_raw: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
) -> torch.Tensor:
    orig_shape = g_raw.shape
    H, K = orig_shape[-2], orig_shape[-1]
    n_tokens = g_raw.numel() // (H * K)
    g_flat = g_raw.contiguous().view(n_tokens, H, K)
    a_c = A_log.contiguous()
    b_c = dt_bias.contiguous()
    out = torch.empty((n_tokens, H, K), device=g_raw.device, dtype=torch.float32)

    bk = triton.next_power_of_2(K)
    bt = 1 if n_tokens <= 16 else (8 if n_tokens <= 256 else 16)
    grid = (triton.cdiv(n_tokens, bt), H)
    _fused_kda_gate_kernel[grid](
        g_flat,
        a_c,
        b_c,
        out,
        n_tokens,
        H=H,
        K=K,
        BLOCK_T=bt,
        BLOCK_K=bk,
        EVEN_K=(bk == K),
        num_warps=4,
    )
    return out.view(orig_shape)
