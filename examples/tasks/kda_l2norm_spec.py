# Copyright 2026 OpenKDA Contributors
# SPDX-License-Identifier: Apache-2.0

"""Real-baseline OpenKDA task spec for KDA L2-Norm Forward on AMD ROCm / MetaX / CUDA.

Uses upstream ``fla.modules.norm.l2norm.l2norm_fwd`` (from ``fla-org/flash-linear-attention``)
as ``baseline_fn`` when installed, and otherwise falls back explicitly to PyTorch
``torch.nn.functional.normalize`` — never a hand-written strawman kernel.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

OP_NAME = "kda_l2norm_fwd"
ATOL = 1e-2
RTOL = 1e-2
MAX_REL_L2 = 0.05
ALLOWED_MUTATED_INDICES = ()

SHAPES = (
    ("T=128_H=32_D=128_bf16", {"T": 128, "H": 32, "D": 128}),
    ("T=2048_H=32_D=128_bf16", {"T": 2048, "H": 32, "D": 128}),
    ("T=16384_H=32_D=128_bf16", {"T": 16384, "H": 32, "D": 128}),
    ("T=65536_H=32_D=128_bf16", {"T": 65536, "H": 32, "D": 128}),
    ("T=16384_H=16_D=96_bf16", {"T": 16384, "H": 16, "D": 96}),
)

_upstream_l2norm_fwd = None
BASELINE_SOURCE = "torch.nn.functional.normalize"
for _mod_path in ("fla.modules.norm.l2norm", "fla.modules.l2norm"):
    try:
        _m = __import__(_mod_path, fromlist=["l2norm_fwd"])
        _upstream_l2norm_fwd = _m.l2norm_fwd
        BASELINE_SOURCE = f"{_mod_path}.l2norm_fwd"
        break
    except ImportError:
        continue


def make_inputs(shape_cfg: dict[str, int], seed: int, device: str) -> tuple[torch.Tensor]:
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if device == "cuda" else device
    # Generate deterministically on CPU for cross-vendor reproducibility (ROCm/MACA/NPU/CUDA)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    dtype = torch.bfloat16 if dev != "cpu" else torch.float32
    x = torch.randn(
        shape_cfg["T"],
        shape_cfg["H"],
        shape_cfg["D"],
        generator=gen,
        dtype=dtype,
    ).to(dev)
    return (x,)


def reference_fn(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt((xf * xf).sum(dim=-1, keepdim=True) + eps)).to(x.dtype)


def baseline_fn(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if _upstream_l2norm_fwd is not None and x.is_cuda:
        out = _upstream_l2norm_fwd(x, eps=eps)
        return out[0] if isinstance(out, tuple) else out
    return F.normalize(x.float(), p=2, dim=-1, eps=eps).to(x.dtype)
