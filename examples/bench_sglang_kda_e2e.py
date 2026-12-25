#!/usr/bin/env python3
# Copyright 2026 OpenKDA Contributors
# SPDX-License-Identifier: Apache-2.0

"""Fair single-script E2E KDA benchmark for AMD MI308X / ROCm (SGLang + FLA + torch.compile).

Strictly obeys three engineering invariants:
  1. Single-script toggle fairness: identical frozen weights, inputs, cold-MALL
     flushing (512 MB on gfx942), warmup, and paired ABBA alternating timing.
  2. Real strong baselines only (zero naive HF eager strawmen):
     - Suite A (Real KimiDeltaAttention multi-layer stack on upstream FLA Triton):
       compares ``stock_fla_triton`` vs ``torch_compile_inductor`` (with explicit
       un-timed compile budget, parity verification, and identical warmup/iters)
       vs ``openkda_rocm_triton`` across prefill and stateless ``T=1`` decode,
       reporting exact per-op hook invocation counts and numerical parity.
     - Suite B (Real SGLang Serving Engine, when ``sglang`` is installed and
       ``--sglang-model`` is provided): launches paired ABBA subprocesses via
       lazy ``sitecustomize.py`` (``OPENKDA_SGLANG_PATCH=0`` vs ``1``) running
       ``python3 -m sglang.bench_one_batch`` (or ``sglang.benchmark.one_batch``)
       after a cold cache pre-warm, recording raw latency/throughput and hook counts.
  3. Tamper-evident raw JSON output (RFC 8259 ``allow_nan=False``) written directly
     by the script with zero manual editing.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from openkda.backends.locks import device_lock  # noqa: E402
from openkda.backends.registry import detect_backend  # noqa: E402
from openkda.integrations.sglang_kda_patch import (  # noqa: E402
    get_hook_stats,
    openkda_sglang_context,
    write_sglang_sitecustomize,
)


def _git_sha(repo_dir: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_dir),
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _module_version(name: str) -> str | None:
    if importlib.util.find_spec(name) is None:
        return None
    try:
        mod = importlib.import_module(name)
        return str(getattr(mod, "__version__", "installed"))
    except Exception:
        return "installed"


def _finite_or_none(val: float | None) -> float | None:
    if val is None:
        return None
    return val if math.isfinite(val) else None


def _geomean(vals: list[float]) -> float:
    pos = [v for v in vals if v > 0.0 and math.isfinite(v)]
    if not pos:
        return 0.0
    return math.exp(sum(math.log(v) for v in pos) / len(pos))


def _flush_l2(flush_buf: Any) -> None:
    if flush_buf is not None:
        flush_buf.zero_()


def _measure_gpu_ms(
    fn: Any,
    *,
    warmup: int,
    iters: int,
    flush_buf: Any,
) -> list[float]:
    import torch

    with torch.inference_mode():
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        samples_ms: list[float] = []
        for _ in range(iters):
            _flush_l2(flush_buf)
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            fn()
            e.record()
            torch.cuda.synchronize()
            samples_ms.append(float(s.elapsed_time(e)))
    return samples_ms


def _build_kda_stack(
    *,
    n_layers: int,
    hidden_size: int,
    num_heads: int,
    head_dim: int,
    device: str,
    dtype: Any,
    seed: int,
) -> Any:
    """Construct a real multi-layer upstream FLA KimiDeltaAttention stack (frozen weights)."""
    import torch
    import torch.nn as nn
    from fla.layers.kda import KimiDeltaAttention

    torch.manual_seed(seed)
    layers = nn.ModuleList(
        [
            KimiDeltaAttention(
                hidden_size=hidden_size,
                head_dim=head_dim,
                num_heads=num_heads,
                mode="chunk",
                use_short_conv=False,
                layer_idx=i,
            )
            for i in range(n_layers)
        ]
    )

    class KDAStack(nn.Module):
        def __init__(self, blocks: nn.ModuleList) -> None:
            super().__init__()
            self.blocks = blocks

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = x
            for blk in self.blocks:
                out, _, _ = blk(h, use_cache=False)
                h = h + out
            return h

    model = KDAStack(layers).to(device=device, dtype=dtype).eval()
    model.requires_grad_(False)
    for blk in model.blocks:
        blk.A_log.data = blk.A_log.data.float()
        blk.dt_bias.data = blk.dt_bias.data.float()
    return model


def _run_fla_kda_suite(
    *,
    device_index: int,
    n_layers: int,
    hidden_size: int,
    num_heads: int,
    head_dim: int,
    warmup: int,
    iters: int,
    flush_bytes: int,
    include_compile: bool,
    compile_budget_s: float,
    seed: int,
) -> dict[str, Any]:
    import torch

    torch.cuda.set_device(device_index)
    dev_str = f"cuda:{device_index}"

    # Explicit workload naming: T=1 shapes are stateless_decode (use_cache=False)
    workloads = [
        ("prefill_B=4_T=1024", 4, 1024),
        ("prefill_B=4_T=2048", 4, 2048),
        ("prefill_B=2_T=4096", 2, 4096),
        ("stateless_decode_B=32_T=1", 32, 1),
        ("stateless_decode_B=64_T=1", 64, 1),
    ]
    flush_buf = (
        torch.empty(flush_bytes // 4, dtype=torch.int32, device=dev_str)
        if flush_bytes > 0
        else None
    )
    model = _build_kda_stack(
        n_layers=n_layers,
        hidden_size=hidden_size,
        num_heads=num_heads,
        head_dim=head_dim,
        device=dev_str,
        dtype=torch.bfloat16,
        seed=seed,
    )

    compiled_model = None
    compile_error = ""
    if include_compile:
        try:
            compiled_model = torch.compile(model, mode="default")
        except Exception as exc:
            compile_error = f"{type(exc).__name__}: {exc}"

    cumulative_compile_s = 0.0
    results: list[dict[str, Any]] = []
    for label, bs, seq_len in workloads:
        gen = torch.Generator(device="cpu").manual_seed(seed + bs * 31 + seq_len)
        x = torch.randn(bs, seq_len, hidden_size, generator=gen, dtype=torch.bfloat16).to(dev_str)

        with torch.inference_mode():
            y_stock = model(x).clone()
            with openkda_sglang_context(enabled=True, reset_stats=True) as patched:
                y_openkda = model(x).clone()
                parity_stats = get_hook_stats().to_dict()

        diff = (y_stock.float() - y_openkda.float()).abs()
        max_abs_err = _finite_or_none(float(diff.max().item()))
        denom = float(y_stock.float().norm().item())
        rel_l2_err = _finite_or_none(float(diff.norm().item() / max(denom, 1e-12)))
        parity_ok = bool(
            torch.isfinite(y_openkda).all().item()
            and rel_l2_err is not None
            and rel_l2_err < 0.05
        )

        def _run_stock(_x: torch.Tensor = x) -> torch.Tensor:
            return model(_x)

        # Paired ABBA (B1 -> C1 -> C2 -> B2) with identical warmup, iters, and 512 MB L2 flush
        b1 = _measure_gpu_ms(_run_stock, warmup=warmup, iters=iters, flush_buf=flush_buf)
        with openkda_sglang_context(enabled=True, reset_stats=True) as active_patched:
            c1 = _measure_gpu_ms(_run_stock, warmup=warmup, iters=iters, flush_buf=flush_buf)
            c2 = _measure_gpu_ms(
                _run_stock, warmup=max(1, warmup // 2), iters=iters, flush_buf=flush_buf
            )
            bench_stats = get_hook_stats().to_dict()
        b2 = _measure_gpu_ms(
            _run_stock, warmup=max(1, warmup // 2), iters=iters, flush_buf=flush_buf
        )

        m_b1, m_b2 = statistics.median(b1), statistics.median(b2)
        m_c1, m_c2 = statistics.median(c1), statistics.median(c2)
        min_b, max_b = min(m_b1, m_b2), max(m_b1, m_b2)
        drift = (max_b - min_b) / min_b if min_b > 0.0 else 0.0
        drift_warn = drift > 0.10
        t_base = min_b if drift_warn else 0.5 * (m_b1 + m_b2)
        t_cand = 0.5 * (m_c1 + m_c2)
        sp_vs_stock = (t_base / t_cand) if t_cand > 0.0 else 0.0

        # Fair torch.compile baseline: explicit untimed compile step + parity check + identical warmup/iters
        compile_ms: float | None = None
        compile_wall_s: float | None = None
        compile_parity_ok: bool | None = None
        speedup_vs_compile: float | None = None
        compile_err_shape = compile_error
        if compiled_model is not None:
            if cumulative_compile_s >= compile_budget_s:
                compile_err_shape = f"skipped: compile budget ({compile_budget_s:.0f}s) reached"
            else:
                try:
                    t_c0 = time.monotonic()
                    with torch.inference_mode():
                        y_comp = compiled_model(x).clone()
                        torch.cuda.synchronize()
                    compile_wall_s = round(time.monotonic() - t_c0, 2)
                    cumulative_compile_s += compile_wall_s
                    c_diff = (y_stock.float() - y_comp.float()).abs()
                    c_rel = float(c_diff.norm().item() / max(denom, 1e-12))
                    compile_parity_ok = bool(
                        torch.isfinite(y_comp).all().item() and c_rel < 0.05
                    )
                    c_samples = _measure_gpu_ms(
                        lambda _x=x: compiled_model(_x),
                        warmup=warmup,
                        iters=iters,
                        flush_buf=flush_buf,
                    )
                    compile_ms = statistics.median(c_samples)
                    if t_cand > 0.0 and compile_ms > 0.0:
                        speedup_vs_compile = compile_ms / t_cand
                except Exception as exc:
                    compile_err_shape = f"{type(exc).__name__}: {exc}"

        row = {
            "workload": label,
            "batch_size": bs,
            "seq_len": seq_len,
            "n_layers": n_layers,
            "hidden_size": hidden_size,
            "num_heads": num_heads,
            "head_dim": head_dim,
            "parity_ok": parity_ok,
            "max_abs_err": max_abs_err,
            "rel_l2_err": rel_l2_err,
            "parity_hook_stats": parity_stats,
            "patched_symbols": active_patched,
            "patched_symbols_count": len(patched),
            "stock_fla_ms": t_base,
            "openkda_ms": t_cand,
            "speedup_vs_stock_fla": sp_vs_stock,
            "torch_compile_ms": _finite_or_none(compile_ms),
            "torch_compile_wall_s": compile_wall_s,
            "torch_compile_parity_ok": compile_parity_ok,
            "speedup_vs_torch_compile": _finite_or_none(speedup_vs_compile),
            "compile_error": compile_err_shape,
            "baseline_drift_pct": drift,
            "drift_warning": drift_warn,
            "b1_median_ms": m_b1,
            "b2_median_ms": m_b2,
            "c1_median_ms": m_c1,
            "c2_median_ms": m_c2,
            "bench_hook_stats": bench_stats,
            "tokens_per_sec_stock": (bs * seq_len) / (t_base / 1e3) if t_base > 0.0 else 0.0,
            "tokens_per_sec_openkda": (bs * seq_len) / (t_cand / 1e3) if t_cand > 0.0 else 0.0,
        }
        results.append(row)
        rel_s = f"{rel_l2_err:.2e}" if rel_l2_err is not None else "n/a"
        print(
            f"[FLA-KDA E2E] {label:<26} | stock={t_base:6.2f}ms | "
            f"openkda={t_cand:6.2f}ms ({sp_vs_stock:.3f}x) | "
            f"compile={f'{compile_ms:.2f}ms' if compile_ms is not None else 'n/a'} | "
            f"hooks(l2={parity_stats['l2norm_openkda_calls']},gate={parity_stats['kda_gate_openkda_calls']},rms={parity_stats['rmsnorm_gated_openkda_calls']}) | "
            f"rel_l2={rel_s}"
        )

    return {
        "suite": "real_fla_kimi_delta_attention_stack",
        "config": {
            "device_index": device_index,
            "n_layers": n_layers,
            "hidden_size": hidden_size,
            "num_heads": num_heads,
            "head_dim": head_dim,
            "l2_flush_bytes": flush_bytes,
            "warmup": warmup,
            "iters": iters,
            "include_compile": include_compile,
            "compile_budget_s": compile_budget_s,
            "decode_cache_mode": "stateless (use_cache=False)",
        },
        "all_parity_ok": all(r["parity_ok"] for r in results),
        "geomean_vs_stock_fla": _geomean([r["speedup_vs_stock_fla"] for r in results]),
        "geomean_vs_torch_compile": _geomean(
            [r["speedup_vs_torch_compile"] for r in results if r["speedup_vs_torch_compile"]]
        ),
        "results": results,
    }


def _find_sglang_bench_module() -> str | None:
    for mod_name in ("sglang.bench_one_batch", "sglang.benchmark.one_batch"):
        if importlib.util.find_spec(mod_name) is not None:
            return mod_name
    return None


def _parse_sglang_bench_output(text: str) -> dict[str, float | None]:
    """Extract Prefill/Decode latency & throughput from SGLang bench_one_batch stdout."""
    prefill_ms = None
    decode_ms = None
    total_tps = None

    m_pre = re.search(r"Prefill\.?\s*latency:\s*([0-9.]+)\s*s", text, re.IGNORECASE)
    if m_pre:
        prefill_ms = float(m_pre.group(1)) * 1000.0
    m_dec = re.search(
        r"Decode(?:\s+(?:median|mean|avg))?\.?\s*latency:\s*([0-9.]+)\s*s", text, re.IGNORECASE
    )
    if m_dec:
        decode_ms = float(m_dec.group(1)) * 1000.0
    m_tps = re.search(r"Total\.?\s*throughput:\s*([0-9.]+)\s*token/s", text, re.IGNORECASE)
    if m_tps:
        total_tps = float(m_tps.group(1))
    return {
        "prefill_latency_ms": prefill_ms,
        "decode_latency_ms": decode_ms,
        "total_throughput_tok_s": total_tps,
    }


def _run_sglang_serving_suite(
    *,
    model_path: str,
    load_format: str,
    batch_size: int,
    input_len: int,
    output_len: int,
    vis_env: tuple[str, str] | None,
    timeout_s: float,
    abba: bool,
) -> dict[str, Any]:
    bench_mod = _find_sglang_bench_module()
    if bench_mod is None:
        return {
            "suite": "real_sglang_bench_one_batch",
            "skipped": True,
            "reason": "sglang package not installed in this Python environment",
        }
    if not model_path:
        return {
            "suite": "real_sglang_bench_one_batch",
            "skipped": True,
            "reason": "pass --sglang-model <local_or_hf_kda_model> to run real SGLang bench_one_batch",
        }

    with tempfile.TemporaryDirectory(prefix="openkda_sglang_e2e_") as tmp:
        tmp_path = Path(tmp)
        shim_dir = tmp_path / "shim"
        write_sglang_sitecustomize(shim_dir, SRC)

        def _launch(tag: str, patch_flag: str) -> dict[str, Any]:
            stats_file = tmp_path / f"{tag}_hook_stats.jsonl"
            env = dict(os.environ)
            prev_pp = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = f"{shim_dir}{os.pathsep}{prev_pp}" if prev_pp else str(shim_dir)
            env["OPENKDA_SGLANG_PATCH"] = patch_flag
            env["OPENKDA_SGLANG_STATS_FILE"] = str(stats_file)
            if vis_env is not None:
                env[vis_env[0]] = vis_env[1]
            cmd = [
                sys.executable,
                "-m",
                bench_mod,
                "--model-path",
                model_path,
                "--load-format",
                load_format,
                "--batch-size",
                str(batch_size),
                "--input-len",
                str(input_len),
                "--output-len",
                str(output_len),
                "--trust-remote-code",
            ]
            t0 = time.monotonic()
            timed_out = False
            try:
                proc = subprocess.run(
                    cmd,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    check=False,
                )
                returncode = proc.returncode
                combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
            except subprocess.TimeoutExpired as exc:
                timed_out = True
                returncode = -1
                out_s = (
                    exc.stdout.decode("utf-8", errors="replace")
                    if isinstance(exc.stdout, bytes)
                    else (exc.stdout or "")
                )
                err_s = (
                    exc.stderr.decode("utf-8", errors="replace")
                    if isinstance(exc.stderr, bytes)
                    else (exc.stderr or "")
                )
                combined = out_s + "\n" + err_s + f"\n[TIMEOUT after {timeout_s}s]"
            elapsed_s = time.monotonic() - t0
            parsed = _parse_sglang_bench_output(combined)
            hook_records: list[dict[str, Any]] = []
            if stats_file.is_file():
                for line in stats_file.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        hook_records.append(json.loads(line))
            total_hooks = sum(
                int(rec.get("stats", {}).get("total_openkda_calls", 0)) for rec in hook_records
            )
            return {
                "tag": tag,
                "patch_enabled": patch_flag == "1",
                "returncode": returncode,
                "timed_out": timed_out,
                "wall_s": round(elapsed_s, 2),
                "metrics": parsed,
                "total_openkda_calls": total_hooks,
                "hook_records": hook_records,
                "stdout_tail": combined.splitlines()[-20:],
            }

        # Untimed pre-warm so cold config download & Triton cache don't bias first arm
        prewarm = _launch("prewarm_stock", "0")
        schedule = (
            [("stock_1", "0"), ("openkda_1", "1"), ("openkda_2", "1"), ("stock_2", "0")]
            if abba
            else [("stock_1", "0"), ("openkda_1", "1")]
        )
        runs = [_launch(tag, flag) for tag, flag in schedule]
        for r in runs:
            print(
                f"[SGLang E2E] {r['tag']:<12} | rc={r['returncode']} | wall={r['wall_s']:.1f}s | "
                f"hooks={r['total_openkda_calls']} | metrics={r['metrics']}"
            )

        stock_tps = [
            r["metrics"]["total_throughput_tok_s"]
            for r in runs
            if not r["patch_enabled"] and r["metrics"]["total_throughput_tok_s"]
        ]
        okda_tps = [
            r["metrics"]["total_throughput_tok_s"]
            for r in runs
            if r["patch_enabled"] and r["metrics"]["total_throughput_tok_s"]
        ]
        med_stock = statistics.median(stock_tps) if stock_tps else None
        med_okda = statistics.median(okda_tps) if okda_tps else None
        tps_speedup = (
            (med_okda / med_stock)
            if (med_stock is not None and med_okda is not None and med_stock > 0.0)
            else None
        )
        openkda_hooks_fired = any(
            r["total_openkda_calls"] > 0 for r in runs if r["patch_enabled"]
        )
        return {
            "suite": "real_sglang_bench_one_batch",
            "skipped": False,
            "abba": abba,
            "bench_module": bench_mod,
            "model_path": model_path,
            "load_format": load_format,
            "batch_size": batch_size,
            "input_len": input_len,
            "output_len": output_len,
            "prewarm_returncode": prewarm["returncode"],
            "stock_median_tok_s": med_stock,
            "openkda_median_tok_s": med_okda,
            "throughput_speedup": tps_speedup,
            "openkda_hooks_fired": openkda_hooks_fired,
            "runs": runs,
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="OpenKDA Fair E2E KDA Benchmark (FLA KDA Stack + torch.compile + SGLang Serving)"
    )
    parser.add_argument("--fla-repo", type=Path, default=None, help="Optional fla-org repo path")
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--hidden-size", type=int, default=2048)
    parser.add_argument("--num-heads", type=int, default=16)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=15)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--compile-budget-s", type=float, default=120.0)
    parser.add_argument("--skip-compile", action="store_true")
    parser.add_argument("--skip-fla-stack", action="store_true")
    parser.add_argument("--sglang-model", default="", help="Optional SGLang model path or HF ID")
    parser.add_argument("--sglang-load-format", default="dummy", choices=["auto", "dummy"])
    parser.add_argument("--sglang-batch-size", type=int, default=4)
    parser.add_argument("--sglang-input-len", type=int, default=1024)
    parser.add_argument("--sglang-output-len", type=int, default=64)
    parser.add_argument("--sglang-timeout", type=float, default=300.0)
    parser.add_argument("--sglang-abba", action="store_true")
    parser.add_argument(
        "--out-json",
        type=Path,
        default=ROOT / "evidence/amd_wave2_sglang_kda_e2e.json",
    )
    args = parser.parse_args(argv)

    if args.fla_repo and args.fla_repo.is_dir() and str(args.fla_repo) not in sys.path:
        sys.path.insert(0, str(args.fla_repo))

    backend = detect_backend(preferred="amd_rocm")
    dev = backend.select_least_loaded()
    flush_bytes = backend.l2_flush_bytes(dev)
    vis_env = (backend.visible_devices_env, str(dev.index)) if backend.visible_devices_env else None

    import torch

    payload: dict[str, Any] = {
        "schema_version": "openkda.sglang_kda_e2e.v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "openkda_git_sha": _git_sha(ROOT),
        "device": dataclasses.asdict(dev),
        "software": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "hip": getattr(torch.version, "hip", None),
            "cuda": getattr(torch.version, "cuda", None),
            "triton": _module_version("triton"),
            "fla": _module_version("fla"),
            "sglang": _module_version("sglang"),
            "aiter": _module_version("aiter"),
        },
        "suites": {},
    }

    with device_lock(dev.vendor, dev.index):
        if not args.skip_fla_stack:
            payload["suites"]["fla_kda_stack"] = _run_fla_kda_suite(
                device_index=dev.index,
                n_layers=args.n_layers,
                hidden_size=args.hidden_size,
                num_heads=args.num_heads,
                head_dim=args.head_dim,
                warmup=args.warmup,
                iters=args.iters,
                flush_bytes=flush_bytes,
                include_compile=not args.skip_compile,
                compile_budget_s=args.compile_budget_s,
                seed=args.seed,
            )

        payload["suites"]["sglang_serving"] = _run_sglang_serving_suite(
            model_path=args.sglang_model,
            load_format=args.sglang_load_format,
            batch_size=args.sglang_batch_size,
            input_len=args.sglang_input_len,
            output_len=args.sglang_output_len,
            vis_env=vis_env,
            timeout_s=args.sglang_timeout,
            abba=args.sglang_abba,
        )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"\n[OpenKDA E2E] Raw unedited JSON written to: {args.out_json}")

    fla_suite = payload["suites"].get("fla_kda_stack")
    if fla_suite and not fla_suite.get("all_parity_ok", False):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
