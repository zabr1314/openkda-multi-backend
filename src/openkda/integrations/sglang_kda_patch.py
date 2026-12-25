# Copyright 2026 OpenKDA Contributors
# SPDX-License-Identifier: Apache-2.0

"""Surgical, reversible OpenKDA pure-Triton kernel hooks for SGLang & FLA KDA/GDN.

Intercepts only the exact verified inference fast paths on GPU tensors while
preserving upstream return types and delegating every unsupported combination
(CPU tensors, empty tensors, autograd/training, LayerNorm, residual/bias/strided
gates, extra kwargs, clamped lower-bound gates, or D > 512) back to the original
implementation:

  1. ``l2norm_fwd``:
     - ``sglang.kernels.ops.attention.fla.l2norm.l2norm_fwd`` (returns ``y``)
     - ``sglang.kernels.ops.attention.fla.kda.l2norm_fwd`` (returns ``y``)
     - ``sglang.srt.layers.attention.fla.l2norm.l2norm_fwd`` (returns ``y``)
     - ``sglang.srt.layers.attention.fla.kda.l2norm_fwd`` (returns ``y``)
     - ``fla.modules.norm.l2norm.l2norm_fwd`` (returns ``(y, rstd)``)
  2. ``fused_kda_gate``:
     - ``fla.ops.kda.gate.fused_kda_gate`` (returns fp32 decay tensor)
  3. ``rms_norm_gated`` (supports ``swish``/``silu`` for GDN & ``sigmoid`` for KDA):
     - ``sglang.kernels.ops.attention.fla.fused_norm_gate.rms_norm_gated``
     - ``sglang.kernels.ops.attention.fla.kda.rms_norm_gated``
     - ``sglang.srt.layers.attention.fla.fused_norm_gate.rms_norm_gated``
     - ``sglang.srt.layers.attention.fla.kda.rms_norm_gated``
     - ``fla.modules.norm.fused_norm_gate.rms_norm_gated``

Zero third-party runtime dependencies at import time: ``torch`` and ``triton``
are imported lazily only when kernels execute on GPU. ``write_sglang_sitecustomize``
uses a pure-stdlib ``sys.meta_path`` lazy import hook so forked SGLang worker
subprocesses never initialize CUDA/HIP prematurely during Python startup.
"""

from __future__ import annotations

import contextlib
import importlib
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class HookStats:
    """Live runtime invocation counters verifying OpenKDA kernels actually ran."""

    l2norm_openkda_calls: int = 0
    l2norm_fallback_calls: int = 0
    kda_gate_openkda_calls: int = 0
    kda_gate_fallback_calls: int = 0
    rmsnorm_gated_openkda_calls: int = 0
    rmsnorm_gated_fallback_calls: int = 0

    @property
    def total_openkda_calls(self) -> int:
        return (
            self.l2norm_openkda_calls
            + self.kda_gate_openkda_calls
            + self.rmsnorm_gated_openkda_calls
        )

    @property
    def total_fallback_calls(self) -> int:
        return (
            self.l2norm_fallback_calls
            + self.kda_gate_fallback_calls
            + self.rmsnorm_gated_fallback_calls
        )

    def to_dict(self) -> dict[str, int]:
        return {
            "l2norm_openkda_calls": self.l2norm_openkda_calls,
            "l2norm_fallback_calls": self.l2norm_fallback_calls,
            "kda_gate_openkda_calls": self.kda_gate_openkda_calls,
            "kda_gate_fallback_calls": self.kda_gate_fallback_calls,
            "rmsnorm_gated_openkda_calls": self.rmsnorm_gated_openkda_calls,
            "rmsnorm_gated_fallback_calls": self.rmsnorm_gated_fallback_calls,
            "total_openkda_calls": self.total_openkda_calls,
            "total_fallback_calls": self.total_fallback_calls,
        }


_STATS = HookStats()
_PATCHED_TARGETS: list[tuple[Any, str, Any]] = []
_TRITON_KERNELS_CACHE: dict[str, Any] | None = None

L2NORM_TARGETS: tuple[tuple[str, bool], ...] = (
    ("sglang.kernels.ops.attention.fla.l2norm", False),
    ("sglang.kernels.ops.attention.fla.kda", False),
    ("sglang.srt.layers.attention.fla.l2norm", False),
    ("sglang.srt.layers.attention.fla.kda", False),
    ("fla.modules.norm.l2norm", True),
    ("fla.ops.kda.chunk", True),
    ("fla.ops.kda.chunk_fwd", True),
)

KDA_GATE_TARGETS: tuple[str, ...] = (
    "fla.ops.kda.gate",
    "fla.ops.kda",
    "fla.ops.kda.chunk",
    "fla.ops.kda.fused_recurrent",
)

RMSNORM_GATED_TARGETS: tuple[str, ...] = (
    "sglang.kernels.ops.attention.fla.fused_norm_gate",
    "sglang.kernels.ops.attention.fla.kda",
    "sglang.srt.layers.attention.fla.fused_norm_gate",
    "sglang.srt.layers.attention.fla.kda",
    "fla.modules.norm.fused_norm_gate",
)


def get_hook_stats() -> HookStats:
    """Return a snapshot copy of OpenKDA SGLang/FLA hook invocation counts."""
    return HookStats(
        l2norm_openkda_calls=_STATS.l2norm_openkda_calls,
        l2norm_fallback_calls=_STATS.l2norm_fallback_calls,
        kda_gate_openkda_calls=_STATS.kda_gate_openkda_calls,
        kda_gate_fallback_calls=_STATS.kda_gate_fallback_calls,
        rmsnorm_gated_openkda_calls=_STATS.rmsnorm_gated_openkda_calls,
        rmsnorm_gated_fallback_calls=_STATS.rmsnorm_gated_fallback_calls,
    )


def reset_hook_stats() -> None:
    """Zero all runtime hook counters."""
    _STATS.l2norm_openkda_calls = 0
    _STATS.l2norm_fallback_calls = 0
    _STATS.kda_gate_openkda_calls = 0
    _STATS.kda_gate_fallback_calls = 0
    _STATS.rmsnorm_gated_openkda_calls = 0
    _STATS.rmsnorm_gated_fallback_calls = 0


def _is_fp32_dtype(dtype_obj: Any) -> bool:
    if dtype_obj is None:
        return True
    name = str(dtype_obj).lower()
    return name in ("torch.float32", "float32", "fp32")


def _load_triton_kernels() -> dict[str, Any]:
    """Lazily define and cache OpenKDA pure-Triton kernels (zero import-time GPU deps)."""
    global _TRITON_KERNELS_CACHE
    if _TRITON_KERNELS_CACHE is not None:
        return _TRITON_KERNELS_CACHE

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
        key=["d_cols", "n_rows_bucket", "STORE_RSTD"],
    )
    @triton.jit(do_not_specialize=["n_rows", "n_rows_bucket"])
    def _l2norm_pow2_kernel(
        x_ptr,
        y_ptr,
        rstd_ptr,
        n_rows,
        n_rows_bucket,
        d_cols: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
        EVEN_D: tl.constexpr,
        STORE_RSTD: tl.constexpr,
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
        if STORE_RSTD:
            tl.store(rstd_ptr + rows, rstd, mask=row_mask)

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_N": 16}, num_warps=4),
            triton.Config({"BLOCK_N": 32}, num_warps=4),
            triton.Config({"BLOCK_N": 32}, num_warps=8),
            triton.Config({"BLOCK_N": 64}, num_warps=8),
        ],
        key=["n_rows_bucket", "STORE_RSTD"],
    )
    @triton.jit(do_not_specialize=["n_rows", "n_rows_bucket"])
    def _l2norm_d96_split_kernel(
        x_ptr,
        y_ptr,
        rstd_ptr,
        n_rows,
        n_rows_bucket,
        BLOCK_N: tl.constexpr,
        STORE_RSTD: tl.constexpr,
        eps,
    ):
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
        if STORE_RSTD:
            tl.store(rstd_ptr + rows, rstd, mask=row_mask)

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

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_N": 4}, num_warps=2),
            triton.Config({"BLOCK_N": 8}, num_warps=4),
            triton.Config({"BLOCK_N": 16}, num_warps=4),
            triton.Config({"BLOCK_N": 32}, num_warps=4),
            triton.Config({"BLOCK_N": 32}, num_warps=8),
            triton.Config({"BLOCK_N": 64}, num_warps=8),
        ],
        key=["d_cols", "n_rows_bucket", "USE_SIGMOID"],
    )
    @triton.jit(do_not_specialize=["n_rows", "n_rows_bucket"])
    def _fused_rmsnorm_gated_kernel(
        x_ptr,
        z_ptr,
        w_ptr,
        y_ptr,
        n_rows,
        n_rows_bucket,
        d_cols: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
        EVEN_D: tl.constexpr,
        USE_SIGMOID: tl.constexpr,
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
        gate = tl.sigmoid(z) if USE_SIGMOID else (z * tl.sigmoid(z))
        y = (x * rstd[:, None] * w[None, :] * gate).to(y_ptr.dtype.element_ty)

        if EVEN_D:
            tl.store(y_ptr + offs, y, mask=row_mask[:, None])
        else:
            col_mask = cols < d_cols
            tl.store(y_ptr + offs, y, mask=row_mask[:, None] & col_mask[None, :])

    def run_l2norm(
        x: torch.Tensor,
        eps: float = 1e-6,
        output_dtype: torch.dtype | None = None,
        *,
        return_rstd: bool = False,
    ) -> Any:
        orig_shape = x.shape
        d_cols = orig_shape[-1]
        x2 = x.reshape(-1, d_cols).contiguous()
        n_rows = x2.shape[0]
        y_dtype = x2.dtype if output_dtype is None else output_dtype
        y = torch.empty(x2.shape, device=x2.device, dtype=y_dtype)
        # Pass `y` as unused rstd_ptr when STORE_RSTD=False (zero throwaway allocation).
        rstd = (
            torch.empty((n_rows,), device=x2.device, dtype=torch.float32)
            if return_rstd
            else y
        )
        bucket = 0 if n_rows <= 8192 else (1 if n_rows <= 131072 else 2)
        if d_cols == 96:
            _l2norm_d96_split_kernel[lambda meta: (triton.cdiv(n_rows, meta["BLOCK_N"]),)](
                x2,
                y,
                rstd,
                n_rows,
                bucket,
                STORE_RSTD=return_rstd,
                eps=eps,
            )
        else:
            bd = triton.next_power_of_2(d_cols)
            _l2norm_pow2_kernel[lambda meta: (triton.cdiv(n_rows, meta["BLOCK_N"]),)](
                x2,
                y,
                rstd,
                n_rows,
                bucket,
                d_cols=d_cols,
                BLOCK_D=bd,
                EVEN_D=(bd == d_cols),
                STORE_RSTD=return_rstd,
                eps=eps,
            )
        y_out = y.reshape(orig_shape)
        if return_rstd:
            return y_out, rstd.reshape(orig_shape[:-1])
        return y_out

    def run_fused_kda_gate(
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
        _fused_kda_gate_kernel[(triton.cdiv(n_tokens, bt), H)](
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

    def run_fused_rmsnorm_gated(
        x: torch.Tensor,
        z: torch.Tensor,
        weight: torch.Tensor,
        *,
        activation: str = "swish",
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
        bucket = 0 if n_rows <= 2048 else (1 if n_rows <= 65536 else 2)
        _fused_rmsnorm_gated_kernel[lambda meta: (triton.cdiv(n_rows, meta["BLOCK_N"]),)](
            x2,
            z2,
            w,
            y,
            n_rows,
            bucket,
            d_cols=d_cols,
            BLOCK_D=bd,
            EVEN_D=(bd == d_cols),
            USE_SIGMOID=(activation == "sigmoid"),
            eps=eps,
        )
        return y.reshape(orig_shape)

    _TRITON_KERNELS_CACHE = {
        "l2norm": run_l2norm,
        "kda_gate": run_fused_kda_gate,
        "rmsnorm_gated": run_fused_rmsnorm_gated,
    }
    return _TRITON_KERNELS_CACHE


def _make_l2norm_wrapper(
    orig_fn: Callable[..., Any],
    *,
    return_rstd: bool,
    kernel_provider: Callable[[], dict[str, Any]] = _load_triton_kernels,
) -> Callable[..., Any]:
    def _wrapped(
        x: Any,
        eps: float = 1e-6,
        output_dtype: Any = None,
    ) -> Any:
        is_eligible = (
            getattr(x, "is_cuda", False)
            and not getattr(x, "requires_grad", False)
            and x.ndim >= 1
            and x.numel() > 0
            and 0 < x.shape[-1] <= 512
        )
        if not is_eligible:
            _STATS.l2norm_fallback_calls += 1
            return orig_fn(x, eps=eps, output_dtype=output_dtype)
        _STATS.l2norm_openkda_calls += 1
        kernels = kernel_provider()
        return kernels["l2norm"](
            x,
            eps=eps,
            output_dtype=output_dtype,
            return_rstd=return_rstd,
        )

    _wrapped.__name__ = getattr(orig_fn, "__name__", "l2norm_fwd")
    _wrapped._openkda_wrapped = True  # type: ignore[attr-defined]
    return _wrapped


def _make_kda_gate_wrapper(
    orig_fn: Callable[..., Any],
    *,
    kernel_provider: Callable[[], dict[str, Any]] = _load_triton_kernels,
) -> Callable[..., Any]:
    def _wrapped(
        g: Any,
        A_log: Any = None,
        dt_bias: Any = None,
        lower_bound: float | None = None,
        output_dtype: Any = None,
        **kwargs: Any,
    ) -> Any:
        is_eligible = (
            not kwargs
            and getattr(g, "is_cuda", False)
            and getattr(A_log, "is_cuda", False)
            and getattr(dt_bias, "is_cuda", False)
            and not getattr(g, "requires_grad", False)
            and not getattr(A_log, "requires_grad", False)
            and not getattr(dt_bias, "requires_grad", False)
            and lower_bound is None
            and _is_fp32_dtype(output_dtype)
            and g.ndim >= 2
            and g.numel() > 0
            and 0 < g.shape[-1] <= 512
            and A_log.numel() == g.shape[-2]
            and dt_bias.numel() == g.shape[-2] * g.shape[-1]
        )
        if not is_eligible:
            _STATS.kda_gate_fallback_calls += 1
            call_kwargs: dict[str, Any] = {
                "A_log": A_log,
                "dt_bias": dt_bias,
                "lower_bound": lower_bound,
                **kwargs,
            }
            if output_dtype is not None:
                call_kwargs["output_dtype"] = output_dtype
            return orig_fn(g, **call_kwargs)
        _STATS.kda_gate_openkda_calls += 1
        kernels = kernel_provider()
        return kernels["kda_gate"](g, A_log, dt_bias)

    _wrapped.__name__ = getattr(orig_fn, "__name__", "fused_kda_gate")
    _wrapped._openkda_wrapped = True  # type: ignore[attr-defined]
    return _wrapped


def _make_rmsnorm_gated_wrapper(
    orig_fn: Callable[..., Any],
    *,
    kernel_provider: Callable[[], dict[str, Any]] = _load_triton_kernels,
) -> Callable[..., Any]:
    def _wrapped(
        x: Any,
        g: Any,
        weight: Any,
        bias: Any = None,
        activation: str = "swish",
        residual: Any = None,
        prenorm: bool = False,
        residual_in_fp32: bool = False,
        eps: float = 1e-6,
        **kwargs: Any,
    ) -> Any:
        is_eligible = (
            not kwargs
            and getattr(x, "is_cuda", False)
            and getattr(g, "is_cuda", False)
            and getattr(weight, "is_cuda", False)
            and not getattr(x, "requires_grad", False)
            and not getattr(g, "requires_grad", False)
            and not getattr(weight, "requires_grad", False)
            and bias is None
            and residual is None
            and not prenorm
            and not residual_in_fp32
            and activation in ("swish", "silu", "sigmoid")
            and x.shape == g.shape
            and x.numel() > 0
            and 0 < x.shape[-1] <= 512
            and getattr(weight, "ndim", 0) == 1
            and weight.shape[0] == x.shape[-1]
        )
        if not is_eligible:
            _STATS.rmsnorm_gated_fallback_calls += 1
            return orig_fn(
                x,
                g,
                weight,
                bias,
                activation=activation,
                residual=residual,
                prenorm=prenorm,
                residual_in_fp32=residual_in_fp32,
                eps=eps,
                **kwargs,
            )
        _STATS.rmsnorm_gated_openkda_calls += 1
        kernels = kernel_provider()
        return kernels["rmsnorm_gated"](x, g, weight, activation=activation, eps=eps)

    _wrapped.__name__ = getattr(orig_fn, "__name__", "rms_norm_gated")
    _wrapped._openkda_wrapped = True  # type: ignore[attr-defined]
    return _wrapped


def _patch_attr(mod: Any, attr: str, replacement: Any) -> bool:
    if not hasattr(mod, attr):
        return False
    orig = getattr(mod, attr)
    if getattr(orig, "_openkda_wrapped", False):
        return False
    setattr(mod, attr, replacement)
    _PATCHED_TARGETS.append((mod, attr, orig))
    return True


def patch_loaded_module(
    mod_name: str,
    mod: Any,
    *,
    kernel_provider: Callable[[], dict[str, Any]] = _load_triton_kernels,
) -> list[str]:
    """Patch a single already-imported target module without importing anything else."""
    patched: list[str] = []
    for target_name, ret_rstd in L2NORM_TARGETS:
        if mod_name == target_name and hasattr(mod, "l2norm_fwd"):
            orig = mod.l2norm_fwd
            if _patch_attr(
                mod,
                "l2norm_fwd",
                _make_l2norm_wrapper(
                    orig, return_rstd=ret_rstd, kernel_provider=kernel_provider
                ),
            ):
                patched.append(f"{mod_name}.l2norm_fwd")
    if mod_name in KDA_GATE_TARGETS and hasattr(mod, "fused_kda_gate"):
        orig = mod.fused_kda_gate
        if _patch_attr(
            mod,
            "fused_kda_gate",
            _make_kda_gate_wrapper(orig, kernel_provider=kernel_provider),
        ):
            patched.append(f"{mod_name}.fused_kda_gate")
    if mod_name in RMSNORM_GATED_TARGETS and hasattr(mod, "rms_norm_gated"):
        orig = mod.rms_norm_gated
        if _patch_attr(
            mod,
            "rms_norm_gated",
            _make_rmsnorm_gated_wrapper(orig, kernel_provider=kernel_provider),
        ):
            patched.append(f"{mod_name}.rms_norm_gated")
    return patched


def install_openkda_sglang_hooks(
    *,
    enable_l2norm: bool = True,
    enable_kda_gate: bool = True,
    enable_rmsnorm_gated: bool = True,
    extra_modules: dict[str, Any] | None = None,
    kernel_provider: Callable[[], dict[str, Any]] = _load_triton_kernels,
) -> list[str]:
    """Patch available SGLang and FLA KDA/GDN Triton ops in-place (idempotent & reversible)."""
    patched: list[str] = []

    def _resolve(mod_name: str) -> Any | None:
        if extra_modules is not None and mod_name in extra_modules:
            return extra_modules[mod_name]
        try:
            return importlib.import_module(mod_name)
        except Exception:
            return None

    if enable_l2norm:
        for mod_name, ret_rstd in L2NORM_TARGETS:
            mod = _resolve(mod_name)
            if mod is not None and hasattr(mod, "l2norm_fwd"):
                orig = mod.l2norm_fwd
                if _patch_attr(
                    mod,
                    "l2norm_fwd",
                    _make_l2norm_wrapper(
                        orig, return_rstd=ret_rstd, kernel_provider=kernel_provider
                    ),
                ):
                    patched.append(f"{mod_name}.l2norm_fwd")

    if enable_kda_gate:
        for mod_name in KDA_GATE_TARGETS:
            mod = _resolve(mod_name)
            if mod is not None and hasattr(mod, "fused_kda_gate"):
                orig = mod.fused_kda_gate
                if _patch_attr(
                    mod,
                    "fused_kda_gate",
                    _make_kda_gate_wrapper(orig, kernel_provider=kernel_provider),
                ):
                    patched.append(f"{mod_name}.fused_kda_gate")

    if enable_rmsnorm_gated:
        for mod_name in RMSNORM_GATED_TARGETS:
            mod = _resolve(mod_name)
            if mod is not None and hasattr(mod, "rms_norm_gated"):
                orig = mod.rms_norm_gated
                if _patch_attr(
                    mod,
                    "rms_norm_gated",
                    _make_rmsnorm_gated_wrapper(orig, kernel_provider=kernel_provider),
                ):
                    patched.append(f"{mod_name}.rms_norm_gated")

    return patched


def uninstall_openkda_sglang_hooks() -> int:
    """Restore every patched SGLang/FLA symbol to its exact original object."""
    restored = 0
    while _PATCHED_TARGETS:
        mod, attr, orig = _PATCHED_TARGETS.pop()
        setattr(mod, attr, orig)
        restored += 1
    return restored


@contextlib.contextmanager
def openkda_sglang_context(
    *,
    enabled: bool = True,
    reset_stats: bool = True,
    extra_modules: dict[str, Any] | None = None,
    kernel_provider: Callable[[], dict[str, Any]] = _load_triton_kernels,
) -> Iterator[list[str]]:
    """Context manager enabling OpenKDA SGLang/FLA hooks cleanly and restoring on exit."""
    if reset_stats:
        reset_hook_stats()
    if not enabled:
        yield []
        return
    patched = install_openkda_sglang_hooks(
        extra_modules=extra_modules,
        kernel_provider=kernel_provider,
    )
    try:
        yield patched
    finally:
        uninstall_openkda_sglang_hooks()


def write_sglang_sitecustomize(shim_dir: Path, openkda_src: Path) -> Path:
    """Write a lazy ``sitecustomize.py`` using a pure-stdlib ``sys.meta_path`` hook.

    Does NOT import ``torch``, ``triton``, ``fla``, or ``sglang`` during Python startup,
    so forked SGLang worker processes never prematurely initialize CUDA/HIP and startup
    paths remain identical between Stock (``OPENKDA_SGLANG_PATCH=0``) and OpenKDA (``1``).
    """
    shim_dir.mkdir(parents=True, exist_ok=True)
    target = shim_dir / "sitecustomize.py"
    code = f"""# Auto-generated by OpenKDA for fair, lazy-import SGLang Serving A/B benchmarking.
import atexit
import importlib.abc
import importlib.machinery
import json
import os
import sys

if os.environ.get("OPENKDA_SGLANG_PATCH", "0") == "1":
    _src = {str(openkda_src)!r}
    if _src not in sys.path:
        sys.path.insert(0, _src)

    _TARGETS = {{
        "sglang.kernels.ops.attention.fla.l2norm",
        "sglang.kernels.ops.attention.fla.kda",
        "sglang.kernels.ops.attention.fla.fused_norm_gate",
        "sglang.srt.layers.attention.fla.l2norm",
        "sglang.srt.layers.attention.fla.kda",
        "sglang.srt.layers.attention.fla.fused_norm_gate",
        "fla.modules.norm.l2norm",
        "fla.modules.norm.fused_norm_gate",
        "fla.ops.kda.gate",
        "fla.ops.kda",
        "fla.ops.kda.chunk",
        "fla.ops.kda.chunk_fwd",
        "fla.ops.kda.fused_recurrent",
    }}
    _PATCHED_NAMES = []

    class _OpenKDALazyLoader(importlib.abc.Loader):
        def __init__(self, orig_loader, fullname):
            self._orig = orig_loader
            self._fullname = fullname

        def __getattr__(self, name):
            return getattr(self._orig, name)

        def create_module(self, spec):
            if hasattr(self._orig, "create_module"):
                return self._orig.create_module(spec)
            return None

        def exec_module(self, module):
            self._orig.exec_module(module)
            try:
                from openkda.integrations.sglang_kda_patch import patch_loaded_module

                _PATCHED_NAMES.extend(patch_loaded_module(self._fullname, module))
            except Exception as exc:
                sys.stderr.write(f"[OpenKDA lazy hook] {{self._fullname}}: {{exc}}\\n")

    class _OpenKDALazyFinder(importlib.abc.MetaPathFinder):
        def __init__(self):
            self._in_progress = set()

        def find_spec(self, fullname, path, target=None):
            if fullname not in _TARGETS or fullname in self._in_progress:
                return None
            self._in_progress.add(fullname)
            try:
                spec = None
                for finder in list(sys.meta_path):
                    if finder is self or not hasattr(finder, "find_spec"):
                        continue
                    spec = finder.find_spec(fullname, path, target)
                    if spec is not None:
                        break
                if spec is not None and spec.loader is not None:
                    spec.loader = _OpenKDALazyLoader(spec.loader, fullname)
                return spec
            finally:
                self._in_progress.discard(fullname)

    sys.meta_path.insert(0, _OpenKDALazyFinder())

    _stats_file = os.environ.get("OPENKDA_SGLANG_STATS_FILE")
    if _stats_file:
        def _dump_stats():
            try:
                from openkda.integrations.sglang_kda_patch import get_hook_stats

                payload = {{
                    "pid": os.getpid(),
                    "patched": sorted(set(_PATCHED_NAMES)),
                    "stats": get_hook_stats().to_dict(),
                }}
                with open(_stats_file, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(payload) + "\\n")
            except Exception:
                pass

        atexit.register(_dump_stats)
"""
    target.write_text(code, encoding="utf-8")
    return target
