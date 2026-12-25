# Copyright 2026 OpenKDA Contributors
# SPDX-License-Identifier: Apache-2.0

"""Real-baseline OpenKDA task spec for Fused KDA Decay Gate (Kimi Delta Attention).

Computes ``g = -exp(A_log) * softplus(g_raw + dt_bias)`` with ``beta=1.0`` and
``threshold=20.0``, matching ``fla.ops.kda.gate.fused_kda_gate`` and SGLang/vLLM
Kimi-K3 / GLM-5-Next KDA inference layers. Uses upstream ``fla.ops.kda.gate``
when installed, falling back explicitly to exact PyTorch ``F.softplus``.
"""

from __future__ import annotations

import contextlib

import torch
import torch.nn.functional as F

OP_NAME = "fused_kda_gate"
ATOL = 1e-2
RTOL = 1e-2
MAX_REL_L2 = 0.02
ALLOWED_MUTATED_INDICES = ()

SHAPES = (
    ("decode_B=16_T=1_H=32_K=128_bf16", {"B": 16, "T": 1, "H": 32, "K": 128}),
    ("decode_B=64_T=1_H=32_K=128_bf16", {"B": 64, "T": 1, "H": 32, "K": 128}),
    ("prefill_B=4_T=512_H=32_K=128_bf16", {"B": 4, "T": 512, "H": 32, "K": 128}),
    ("prefill_B=4_T=2048_H=32_K=128_bf16", {"B": 4, "T": 2048, "H": 32, "K": 128}),
    ("prefill_B=4_T=1024_H=16_K=96_bf16", {"B": 4, "T": 1024, "H": 16, "K": 96}),
)

_upstream_kda_gate = None
BASELINE_SOURCE = "torch.nn.functional.softplus"
with contextlib.suppress(ImportError):
    from fla.ops.kda.gate import fused_kda_gate as _fla_fused_kda_gate  # type: ignore[import-not-found]

    _upstream_kda_gate = _fla_fused_kda_gate
    BASELINE_SOURCE = "fla.ops.kda.gate.fused_kda_gate"


def make_inputs(
    shape_cfg: dict[str, int], seed: int, device: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if device == "cuda" else device
    gen = torch.Generator(device="cpu").manual_seed(seed)
    dtype = torch.bfloat16 if dev != "cpu" else torch.float32
    B, T, H, K = shape_cfg["B"], shape_cfg["T"], shape_cfg["H"], shape_cfg["K"]
    g_raw = torch.randn(B, T, H, K, generator=gen, dtype=dtype).to(dev)
    # Keep A_log in realistic KDA range [-4, 1] and dt_bias in [-3, 3]
    A_log = (torch.rand(H, generator=gen, dtype=torch.float32) * 5.0 - 4.0).to(dev)
    dt_bias = (torch.randn(H * K, generator=gen, dtype=torch.float32) * 1.5).to(dev)
    return (g_raw, A_log, dt_bias)


def reference_fn(
    g_raw: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
) -> torch.Tensor:
    H, K = g_raw.shape[-2], g_raw.shape[-1]
    x = g_raw.float() + dt_bias.float().view(1, 1, H, K)
    decay = -torch.exp(A_log.float()).view(1, 1, H, 1) * F.softplus(x, beta=1.0, threshold=20.0)
    return decay.to(torch.float32)


def baseline_fn(
    g_raw: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
) -> torch.Tensor:
    if _upstream_kda_gate is not None and g_raw.is_cuda:
        out = _upstream_kda_gate(g_raw, A_log, dt_bias=dt_bias)
        return out[0] if isinstance(out, tuple) else out
    return reference_fn(g_raw, A_log, dt_bias)
