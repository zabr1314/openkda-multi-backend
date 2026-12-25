# Copyright 2026 OpenKDA Contributors
# SPDX-License-Identifier: Apache-2.0

"""Seed pure-Triton Fused RMSNorm + SiLU Gate kernel (single-pass HBM fusion)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_rmsnorm_gated_kernel(
    x_ptr,
    z_ptr,
    w_ptr,
    y_ptr,
    n_rows,
    d_cols: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    EVEN_D: tl.constexpr,
    eps,
):
    pid = tl.program_id(0).to(tl.int64)
    rows = pid * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    cols = tl.arange(0, BLOCK_D)
    row_mask = rows < n_rows
    offs = rows[:, None] * d_cols + cols[None, :]

    if EVEN_D:
        w = tl.load(w_ptr + cols).to(tl.float32)
        x = tl.load(x_ptr + offs, mask=row_mask[:, None], other=0.0).to(tl.float32)
        z = tl.load(z_ptr + offs, mask=row_mask[:, None], other=0.0).to(tl.float32)
    else:
        col_mask = cols < d_cols
        w = tl.load(w_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
        full_mask = row_mask[:, None] & col_mask[None, :]
        x = tl.load(x_ptr + offs, mask=full_mask, other=0.0).to(tl.float32)
        z = tl.load(z_ptr + offs, mask=full_mask, other=0.0).to(tl.float32)

    mean_sq = tl.sum(x * x, axis=1) * (1.0 / d_cols)
    rstd = tl.rsqrt(mean_sq + eps)
    silu_z = z * tl.sigmoid(z)
    y = (x * rstd[:, None] * w[None, :] * silu_z).to(y_ptr.dtype.element_ty)

    if EVEN_D:
        tl.store(y_ptr + offs, y, mask=row_mask[:, None])
    else:
        col_mask = cols < d_cols
        tl.store(y_ptr + offs, y, mask=row_mask[:, None] & col_mask[None, :])


def run(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    orig_shape = x.shape
    d_cols = orig_shape[-1]
    x2 = x.reshape(-1, d_cols).contiguous()
    z2 = z.reshape(-1, d_cols).contiguous()
    w = weight.contiguous()
    n_rows = x2.shape[0]
    y = torch.empty_like(x2)

    bd = triton.next_power_of_2(d_cols)
    bn = 8 if bd <= 128 else 4
    grid = (triton.cdiv(n_rows, bn),)
    _fused_rmsnorm_gated_kernel[grid](
        x2,
        z2,
        w,
        y,
        n_rows,
        d_cols=d_cols,
        BLOCK_N=bn,
        BLOCK_D=bd,
        EVEN_D=(bd == d_cols),
        eps=eps,
        num_warps=4,
    )
    return y.reshape(orig_shape)
