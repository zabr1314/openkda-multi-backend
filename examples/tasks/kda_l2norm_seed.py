# Copyright 2026 OpenKDA Contributors
# SPDX-License-Identifier: Apache-2.0

"""Seed pure-Triton KDA L2-Norm candidate kernel for OpenKDA evolutionary search."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _kda_l2norm_rocm_kernel(
    x_ptr,
    y_ptr,
    n_rows,
    d_cols: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    EVEN_D: tl.constexpr,
    eps,
):
    pid = tl.program_id(0)
    rows = (pid * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    cols = tl.arange(0, BLOCK_D)
    row_mask = rows < n_rows
    offs = rows[:, None] * d_cols + cols[None, :]
    if EVEN_D:
        x = tl.load(x_ptr + offs, mask=row_mask[:, None], other=0.0).to(tl.float32)
    else:
        col_mask = cols < d_cols
        x = tl.load(
            x_ptr + offs, mask=row_mask[:, None] & col_mask[None, :], other=0.0
        ).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=1) + eps)
    y = (x * rstd[:, None]).to(y_ptr.dtype.element_ty)
    if EVEN_D:
        tl.store(y_ptr + offs, y, mask=row_mask[:, None])
    else:
        col_mask = cols < d_cols
        tl.store(y_ptr + offs, y, mask=row_mask[:, None] & col_mask[None, :])


def run(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    orig_shape = x.shape
    x2 = x.reshape(-1, orig_shape[-1]).contiguous()
    n_rows, d_cols = x2.shape
    y = torch.empty_like(x2)
    bd = triton.next_power_of_2(d_cols)
    bn = 16 if bd <= 128 else 8
    grid = (triton.cdiv(n_rows, bn),)
    _kda_l2norm_rocm_kernel[grid](
        x2,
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
