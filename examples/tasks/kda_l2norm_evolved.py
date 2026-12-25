# Copyright 2026 OpenKDA Contributors
# SPDX-License-Identifier: Apache-2.0

"""AMD gfx942 / Wave64-tuned pure-Triton KDA L2-Norm candidate kernel.

Addresses the non-power-of-2 D=96 masking overhead (0.91x vs upstream FLA in
the Gen-0 seed on AMD gfx942) by:
  1. Adding a specialized unmasked 64+32 split-tile path for D=96 (zero wasted
     padded lane fetches and clean 128-bit coalesced vector loads).
  2. Autotuning BLOCK_N and Wave64-safe num_warps (2, 4, 8) for both D=128
     and general D shapes across small decode and 65K long-context prefills.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_N": 8}, num_warps=2),
        triton.Config({"BLOCK_N": 16}, num_warps=4),
        triton.Config({"BLOCK_N": 32}, num_warps=4),
        triton.Config({"BLOCK_N": 32}, num_warps=8),
        triton.Config({"BLOCK_N": 64}, num_warps=8),
    ],
    key=["d_cols", "n_rows_bucket"],
)
@triton.jit(do_not_specialize=["n_rows", "n_rows_bucket"])
def _kda_l2norm_pow2_kernel(
    x_ptr,
    y_ptr,
    n_rows,
    n_rows_bucket,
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
        x = tl.load(x_ptr + offs, mask=row_mask[:, None], other=0.0).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(x * x, axis=1) + eps)
        y = (x * rstd[:, None]).to(y_ptr.dtype.element_ty)
        tl.store(y_ptr + offs, y, mask=row_mask[:, None])
    else:
        col_mask = cols < d_cols
        full_mask = row_mask[:, None] & col_mask[None, :]
        x = tl.load(x_ptr + offs, mask=full_mask, other=0.0).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(x * x, axis=1) + eps)
        y = (x * rstd[:, None]).to(y_ptr.dtype.element_ty)
        tl.store(y_ptr + offs, y, mask=full_mask)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_N": 16}, num_warps=4),
        triton.Config({"BLOCK_N": 32}, num_warps=4),
        triton.Config({"BLOCK_N": 32}, num_warps=8),
        triton.Config({"BLOCK_N": 64}, num_warps=8),
    ],
    key=["n_rows_bucket"],
)
@triton.jit(do_not_specialize=["n_rows", "n_rows_bucket"])
def _kda_l2norm_d96_split_kernel(
    x_ptr,
    y_ptr,
    n_rows,
    n_rows_bucket,
    BLOCK_N: tl.constexpr,
    eps,
):
    """Exact 64+32 unmasked split load/store for D=96 (zero wasted padding lanes)."""
    pid = tl.program_id(0).to(tl.int64)
    rows = pid * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    row_mask = rows < n_rows
    base = rows[:, None] * 96

    c0 = tl.arange(0, 64)
    c1 = 64 + tl.arange(0, 32)
    x0 = tl.load(x_ptr + base + c0[None, :], mask=row_mask[:, None], other=0.0).to(tl.float32)
    x1 = tl.load(x_ptr + base + c1[None, :], mask=row_mask[:, None], other=0.0).to(tl.float32)

    sq = tl.sum(x0 * x0, axis=1) + tl.sum(x1 * x1, axis=1)
    rstd = tl.rsqrt(sq + eps)

    tl.store(
        y_ptr + base + c0[None, :],
        (x0 * rstd[:, None]).to(y_ptr.dtype.element_ty),
        mask=row_mask[:, None],
    )
    tl.store(
        y_ptr + base + c1[None, :],
        (x1 * rstd[:, None]).to(y_ptr.dtype.element_ty),
        mask=row_mask[:, None],
    )


def run(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    orig_shape = x.shape
    d_cols = orig_shape[-1]
    x2 = x.reshape(-1, d_cols).contiguous()
    n_rows = x2.shape[0]
    y = torch.empty_like(x2)
    bucket = 0 if n_rows <= 8192 else (1 if n_rows <= 131072 else 2)

    if d_cols == 96:
        _kda_l2norm_d96_split_kernel[lambda meta: (triton.cdiv(n_rows, meta["BLOCK_N"]),)](
            x2,
            y,
            n_rows,
            bucket,
            eps=eps,
        )
    else:
        bd = triton.next_power_of_2(d_cols)
        _kda_l2norm_pow2_kernel[lambda meta: (triton.cdiv(n_rows, meta["BLOCK_N"]),)](
            x2,
            y,
            n_rows,
            bucket,
            d_cols=d_cols,
            BLOCK_D=bd,
            EVEN_D=(bd == d_cols),
            eps=eps,
        )
    return y.reshape(orig_shape)
