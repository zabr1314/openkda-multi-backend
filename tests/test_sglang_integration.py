# Copyright 2026 OpenKDA Contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for OpenKDA SGLang/FLA integration hooks and E2E benchmark helpers."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import types
from pathlib import Path

from openkda.integrations.sglang_kda_patch import (
    get_hook_stats,
    install_openkda_sglang_hooks,
    openkda_sglang_context,
    reset_hook_stats,
    uninstall_openkda_sglang_hooks,
    write_sglang_sitecustomize,
)


class _FakeTensor:
    """Lightweight GPU-like tensor stub for zero-GPU unit testing of hook routing."""

    def __init__(
        self,
        shape: tuple[int, ...],
        *,
        is_cuda: bool = True,
        requires_grad: bool = False,
        tag: str = "x",
    ) -> None:
        self.shape = shape
        self.ndim = len(shape)
        self.is_cuda = is_cuda
        self.requires_grad = requires_grad
        self.tag = tag

    def numel(self) -> int:
        n = 1
        for s in self.shape:
            n *= s
        return n


def test_sglang_vs_fla_l2norm_return_contracts_and_restore():
    sglang_l2 = types.ModuleType("sglang.kernels.ops.attention.fla.l2norm")
    sglang_srt_l2 = types.ModuleType("sglang.srt.layers.attention.fla.l2norm")
    fla_l2 = types.ModuleType("fla.modules.norm.l2norm")

    def orig_sglang(x, eps=1e-6, output_dtype=None):
        return ("orig_sglang", x.tag)

    def orig_srt(x, eps=1e-6, output_dtype=None):
        return ("orig_srt", x.tag)

    def orig_fla(x, eps=1e-6, output_dtype=None):
        return ("orig_fla_y", x.tag), ("orig_fla_rstd", x.tag)

    sglang_l2.l2norm_fwd = orig_sglang  # type: ignore[attr-defined]
    sglang_srt_l2.l2norm_fwd = orig_srt  # type: ignore[attr-defined]
    fla_l2.l2norm_fwd = orig_fla  # type: ignore[attr-defined]

    def fake_kernels():
        def run_l2(x, eps=1e-6, output_dtype=None, *, return_rstd=False):
            return (("openkda_y", x.tag), ("openkda_rstd", x.tag)) if return_rstd else ("openkda_y", x.tag)

        return {"l2norm": run_l2}

    extra = {
        "sglang.kernels.ops.attention.fla.l2norm": sglang_l2,
        "sglang.srt.layers.attention.fla.l2norm": sglang_srt_l2,
        "fla.modules.norm.l2norm": fla_l2,
    }
    reset_hook_stats()
    with openkda_sglang_context(enabled=True, extra_modules=extra, kernel_provider=fake_kernels) as patched:
        assert "sglang.kernels.ops.attention.fla.l2norm.l2norm_fwd" in patched
        assert "sglang.srt.layers.attention.fla.l2norm.l2norm_fwd" in patched
        assert "fla.modules.norm.l2norm.l2norm_fwd" in patched

        gpu_t = _FakeTensor((4, 16, 128), is_cuda=True, tag="gpu")
        assert sglang_l2.l2norm_fwd(gpu_t) == ("openkda_y", "gpu")
        assert sglang_srt_l2.l2norm_fwd(gpu_t) == ("openkda_y", "gpu")
        assert fla_l2.l2norm_fwd(gpu_t) == (("openkda_y", "gpu"), ("openkda_rstd", "gpu"))

        # CPU / requires_grad / empty / D > 512 cleanly fall back
        cpu_t = _FakeTensor((4, 16, 128), is_cuda=False, tag="cpu")
        grad_t = _FakeTensor((4, 16, 128), is_cuda=True, requires_grad=True, tag="grad")
        empty_t = _FakeTensor((0, 16, 128), is_cuda=True, tag="empty")
        wide_t = _FakeTensor((4, 16, 1024), is_cuda=True, tag="wide")
        assert sglang_l2.l2norm_fwd(cpu_t) == ("orig_sglang", "cpu")
        assert fla_l2.l2norm_fwd(grad_t) == (("orig_fla_y", "grad"), ("orig_fla_rstd", "grad"))
        assert sglang_l2.l2norm_fwd(empty_t) == ("orig_sglang", "empty")
        assert sglang_l2.l2norm_fwd(wide_t) == ("orig_sglang", "wide")

        stats = get_hook_stats()
        assert stats.l2norm_openkda_calls == 3
        assert stats.l2norm_fallback_calls == 4

    assert sglang_l2.l2norm_fwd is orig_sglang
    assert sglang_srt_l2.l2norm_fwd is orig_srt
    assert fla_l2.l2norm_fwd is orig_fla


def test_fused_kda_gate_wrapper_routing_and_zero_torch_fallbacks():
    gate_mod = types.ModuleType("fla.ops.kda.gate")

    def orig_gate(g, A_log=None, dt_bias=None, lower_bound=None, output_dtype="torch.float32", **kw):
        return ("orig_gate", lower_bound, output_dtype, bool(kw))

    gate_mod.fused_kda_gate = orig_gate  # type: ignore[attr-defined]

    def fake_kernels():
        return {"kda_gate": lambda g, a, b: ("openkda_gate", g.shape)}

    extra = {"fla.ops.kda.gate": gate_mod}
    reset_hook_stats()
    with openkda_sglang_context(enabled=True, extra_modules=extra, kernel_provider=fake_kernels):
        g = _FakeTensor((2, 16, 4, 128), is_cuda=True)
        a = _FakeTensor((4,), is_cuda=True)
        b = _FakeTensor((4 * 128,), is_cuda=True)
        assert gate_mod.fused_kda_gate(g, a, b) == ("openkda_gate", (2, 16, 4, 128))
        # Fallbacks: lower_bound set, non-fp32 dtype, A_log requires_grad, CPU dt_bias
        assert gate_mod.fused_kda_gate(g, a, b, lower_bound=-5.0)[0] == "orig_gate"
        assert gate_mod.fused_kda_gate(g, a, b, output_dtype="torch.bfloat16")[0] == "orig_gate"
        a_grad = _FakeTensor((4,), is_cuda=True, requires_grad=True)
        assert gate_mod.fused_kda_gate(g, a_grad, b)[0] == "orig_gate"
        b_cpu = _FakeTensor((4 * 128,), is_cuda=False)
        assert gate_mod.fused_kda_gate(g, a, b_cpu)[0] == "orig_gate"
        st = get_hook_stats()
        assert st.kda_gate_openkda_calls == 1
        assert st.kda_gate_fallback_calls == 4
    assert gate_mod.fused_kda_gate is orig_gate


def test_rmsnorm_gated_swish_and_sigmoid_routing_and_fallbacks():
    mod = types.ModuleType("sglang.kernels.ops.attention.fla.fused_norm_gate")

    def orig_rms(
        x,
        g,
        weight,
        bias=None,
        activation="swish",
        residual=None,
        prenorm=False,
        residual_in_fp32=False,
        eps=1e-6,
        **kwargs,
    ):
        return ("orig_rms", activation, bool(kwargs))

    mod.rms_norm_gated = orig_rms  # type: ignore[attr-defined]
    seen_acts: list[str] = []

    def fake_kernels():
        def run_rms(x, z, weight, *, activation="swish", eps=1e-6):
            seen_acts.append(activation)
            return ("openkda_rms", activation)

        return {"rmsnorm_gated": run_rms}

    extra = {"sglang.kernels.ops.attention.fla.fused_norm_gate": mod}
    reset_hook_stats()
    patched = install_openkda_sglang_hooks(
        enable_l2norm=False,
        enable_kda_gate=False,
        enable_rmsnorm_gated=True,
        extra_modules=extra,
        kernel_provider=fake_kernels,
    )
    try:
        assert patched == ["sglang.kernels.ops.attention.fla.fused_norm_gate.rms_norm_gated"]
        assert (
            install_openkda_sglang_hooks(
                enable_l2norm=False,
                enable_kda_gate=False,
                enable_rmsnorm_gated=True,
                extra_modules=extra,
                kernel_provider=fake_kernels,
            )
            == []
        )

        x = _FakeTensor((16, 32, 128), is_cuda=True)
        g = _FakeTensor((16, 32, 128), is_cuda=True)
        w = _FakeTensor((128,), is_cuda=True)
        w_grad = _FakeTensor((128,), is_cuda=True, requires_grad=True)
        assert mod.rms_norm_gated(x, g, w, None, "sigmoid") == ("openkda_rms", "sigmoid")
        assert mod.rms_norm_gated(x, g, w, None, "swish") == ("openkda_rms", "swish")
        # Fallbacks: weight requires_grad, bias, residual, prenorm, extra kwargs
        assert mod.rms_norm_gated(x, g, w_grad, None, "swish")[0] == "orig_rms"
        assert mod.rms_norm_gated(x, g, w, w, "swish")[0] == "orig_rms"
        assert mod.rms_norm_gated(x, g, w, None, "swish", residual=x)[0] == "orig_rms"
        assert mod.rms_norm_gated(x, g, w, None, "swish", prenorm=True)[0] == "orig_rms"
        assert mod.rms_norm_gated(x, g, w, None, "swish", group_size=64) == ("orig_rms", "swish", True)

        assert seen_acts == ["sigmoid", "swish"]
        st = get_hook_stats()
        assert st.rmsnorm_gated_openkda_calls == 2
        assert st.rmsnorm_gated_fallback_calls == 5
    finally:
        assert uninstall_openkda_sglang_hooks() == 1
        assert mod.rms_norm_gated is orig_rms


def test_lazy_sitecustomize_does_not_eager_import_torch_and_bench_parser(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    shim_dir = tmp_path / "shim"
    shim = write_sglang_sitecustomize(shim_dir, repo_root / "src")
    assert shim.is_file()

    # Subprocess smoke test: sitecustomize.py with OPENKDA_SGLANG_PATCH=1 must NOT eagerly import torch
    stats_out = tmp_path / "stats.jsonl"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(shim_dir)
    env["OPENKDA_SGLANG_PATCH"] = "1"
    env["OPENKDA_SGLANG_STATS_FILE"] = str(stats_out)
    proc = subprocess.run(
        [sys.executable, "-c", "import sys; assert 'torch' not in sys.modules; print('LAZY_OK')"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "LAZY_OK" in proc.stdout
    assert stats_out.is_file()
    dumped = json.loads(stats_out.read_text(encoding="utf-8").strip())
    assert dumped["stats"]["total_openkda_calls"] == 0

    # Verify SGLang bench_one_batch output parser across BOTH Decode formats
    sys.path.insert(0, str(repo_root / "examples"))
    try:
        import bench_sglang_kda_e2e as bmod

        sample_a = (
            "Prefill. latency: 0.1425 s, throughput: 28743.8 token/s\n"
            "Decode median. latency: 0.0142 s, throughput: 281.7 token/s\n"
            "Total. throughput: 4123.5 token/s\n"
        )
        parsed_a = bmod._parse_sglang_bench_output(sample_a)
        assert abs((parsed_a["prefill_latency_ms"] or 0.0) - 142.5) < 1e-6
        assert abs((parsed_a["decode_latency_ms"] or 0.0) - 14.2) < 1e-6
        assert abs((parsed_a["total_throughput_tok_s"] or 0.0) - 4123.5) < 1e-6

        sample_b = (
            "Prefill. latency: 0.0800 s\n"
            "Decode. latency: 0.0115 s\n"
            "Total. throughput: 5000.0 token/s\n"
        )
        parsed_b = bmod._parse_sglang_bench_output(sample_b)
        assert abs((parsed_b["decode_latency_ms"] or 0.0) - 11.5) < 1e-6
        assert abs((parsed_b["total_throughput_tok_s"] or 0.0) - 5000.0) < 1e-6
    finally:
        sys.path.remove(str(repo_root / "examples"))
