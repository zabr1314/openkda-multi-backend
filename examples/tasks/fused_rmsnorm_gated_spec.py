# Copyright 2026 OpenKDA Contributors
# SPDX-License-Identifier: Apache-2.0

"""Real-baseline OpenKDA task spec for Fused RMSNorm + SiLU Output Gate (SGLang / KDA / GDN).

Computes ``y = rmsnorm(x, weight, eps) * silu(z)``, used at the output projection
of Kimi Delta Attention (KDA) and Gated DeltaNet (GDN) layers in SGLang, vLLM,
and ``fla-org/flash-linear-attention``. Uses upstream ``fla.modules.fused_norm_gate``
when installed, else exact PyTorch FP32 reference.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

OP_NAME = "fused_rmsnorm_gated"
ATOL = 2e-2
RTOL = 2e-2
MAX_REL_L2 = 0.05
ALLOWED_MUTATED_INDICES = ()

SHAPES = (
    ("decode_T=64_H=32_D=128_bf16", {"T": 64, "H": 32, "D": 128}),
    ("prefill_T=2048_H=32_D=128_bf16", {"T": 2048, "H": 32, "D": 128}),
    ("prefill_T=8192_H=32_D=128_bf16", {"T": 8192, "H": 32, "D": 128}),
    ("prefill_T=16384_H=32_D=128_bf16", {"T": 16384, "H": 32, "D": 128}),
    ("prefill_T=8192_H=16_D=96_bf16", {"T": 8192, "H": 16, "D": 96}),
)

_upstream_rms_norm_gated = None
BASELINE_SOURCE = "torch_fp32_rmsnorm_silu"
for _mod_path in ("fla.modules.norm.fused_norm_gate", "fla.modules.fused_norm_gate"):
    try:
        _m = __import__(_mod_path, fromlist=["rms_norm_gated"])
        _upstream_rms_norm_gated = _m.rms_norm_gated
        BASELINE_SOURCE = f"{_mod_path}.rms_norm_gated"
        break
    except ImportError:
        continue


def make_inputs(
    shape_cfg: dict[str, int], seed: int, device: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if device == "cuda" else device
    gen = torch.Generator(device="cpu").manual_seed(seed)
    dtype = torch.bfloat16 if dev != "cpu" else torch.float32
    T, H, D = shape_cfg["T"], shape_cfg["H"], shape_cfg["D"]
    x = torch.randn(T, H, D, generator=gen, dtype=dtype).to(dev)
    z = torch.randn(T, H, D, generator=gen, dtype=dtype).to(dev)
    weight = (torch.ones(D, dtype=dtype) + 0.1 * torch.randn(D, generator=gen, dtype=dtype)).to(dev)
    return (x, z, weight)


def reference_fn(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    xf = x.float()
    zf = z.float()
    wf = weight.float()
    rstd = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + eps)
    return (xf * rstd * wf * F.silu(zf)).to(x.dtype)


def baseline_fn(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    if _upstream_rms_norm_gated is not None and x.is_cuda:
        out = _upstream_rms_norm_gated(x, z, weight, bias=None, activation="swish", eps=eps)
        return out[0] if isinstance(out, tuple) else out
    return reference_fn(x, z, weight, eps=eps)
