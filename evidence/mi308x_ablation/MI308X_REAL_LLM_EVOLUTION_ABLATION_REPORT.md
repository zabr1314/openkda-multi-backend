# Live Air-Gapped Open-Source LLM Autonomous Kernel Evolution (`llm_simulated=false`) & End-to-End Serving Ablation on AMD Instinct MI308X

> **Exact Probed Hardware**: `AMD Instinct MI308X` (`gfx942:sramecc+:xnack-`, Card Model `0x74b6`, SKU `M3080202`, **80 CUs**, **191.69 GiB HBM3**, `wave64`, `torch 2.12.0+git6bbd260`, `HIP 7.2.53211`, `triton 3.7.1`).
> **Local Open-Source Model**: `Qwen/Qwen2.5-Coder-7B-Instruct` (loaded locally in BF16 on the same MI308X, `14.19 GiB` VRAM, **zero external paid APIs**, **`llm_simulated=false`**).
> **Anti-Cheat Referee**: Isolated `python3 -I` child process per generation + fresh independent tensor check + output alias/memoization check + dynamic `M=4` decode check + **512 MB L2/LLC cold-cache flush** + **ABBA alternating HIP event timing** (`n=40` samples).

---

## 1. Controlled A/B Ablation: Raw 7B Model vs. KernelForge `SKILL.md` + Fail-Closed Referee

| Target Kernel | Arm A: Raw `Qwen2.5-Coder-7B-Instruct` (No `SKILL.md`) | Arm B: Same `Qwen2.5-Coder-7B-Instruct` + KernelForge `SKILL.md` + Isolated Verifier | Delta |
|---|---|---|---|
| **`openkda_l2norm_bf16`** (`M=65536, N=128`) | **`0 / 4` PASS** (`TypeError` → `NameError` → `NameError` → `CompilationError`) | **Gen 0 PASS** (`0.1456 ms`, `1.112×`, `230.5 GB/s`) → Gen 1–3 self-healing → **Gen 4 PASS: `0.0237 ms` vs `0.1576 ms` Eager = `6.639×` speedup, `1413.4 GB/s` HBM3** (`max_abs_err=0.000977`, `anti_cheat_passed=true`) | **`0% → 6.639×`** (`6.14×` Gen 0→4 self-evolution!) |
| **`qwen_rmsnorm_bf16`** (`M=4096, N=3584` non-pow2) | **`0 / 4` PASS** (`CompilationError` `x[i]` + LayerNorm formula confusion) | Gen 0–1 `NameError` self-healing → **Gen 2 PASS: `0.0405 ms` vs `0.2478 ms` Eager = `6.118×` speedup, `1450.1 GB/s` HBM3** (`max_abs_err=0.015625`, `anti_cheat_passed=true`) | **`0% → 6.118×`** |

**Key Engineering Finding**: Even a compact **7B local open-source model** fails `0 / 8` zero-shot on ROCm Triton 3.7 (`x_ptr[i]` scalar indexing, `@triton.jit(num_warps=...)`, non-constexpr globals, LayerNorm vs RMSNorm confusion). Equipping the **exact same weights** with KernelForge's pluggable `MI308X_TRITON_SKILL.md` and Fail-Closed subprocess referee unlocks autonomous multi-generation self-healing and **6.12×–6.64× real cold-LLC speedups (`1,413–1,450 GB/s` HBM3)** — with zero human-written Triton code.

---

## 2. Real End-to-End `Qwen2.5-Coder-7B-Instruct` Serving Benchmark (Self-Evolved Kernel Plugged Into All 57 RMSNorm Layers)

We monkey-patched the Gen 2 Triton RMSNorm kernel autonomously evolved by `Qwen2.5-Coder-7B-Instruct` directly into all **57 `Qwen2RMSNorm` layers** of `Qwen2.5-Coder-7B-Instruct` on the MI308X (`batch_size=4`, `prompt_tokens=995`, `decode_steps=48`, greedy decoding `do_sample=False`, `use_cache=True`):

| Metric | PyTorch Eager Baseline | With Self-Evolved Triton RMSNorm (57 Layers) | Real Speedup |
|---|---|---|---|
| **Prefill TTFT (median)** | `383.61 ms` | **`373.58 ms`** | **`1.027×`** |
| **Decode TPOT (median)** | `18.53 ms/step` | **`16.54 ms/step`** | **`1.120×` (+12.0%)** |
| **Total 48-Step Gen (median)** | `1254.59 ms` | **`1151.12 ms`** | **`1.090×`** |
| **End-to-End Throughput** | `153.0 tok/s` | **`166.8 tok/s`** | **`1.090×` (+9.0%)** |

> **Honest Numerical Fidelity Disclosure**: First `24 / 24` greedy tokens of `sample0` match 100% identically (`[16, 13, 3070, 51682, ...]`); across the full `batch_size=4 × 48 = 192` generated tokens, `token_agreement_ratio = 0.7656` (`exact_greedy_token_match: false`), reflecting expected `bf16` rounding drift accumulated across 57 autoregressive Transformer layers when `max_abs_err = 0.015625` (1 ULP at scale ~2.0).

---

## 3. Raw Evidence Artifacts
- Arm A Control Baseline (`0/8`): [`mi308x_armA_noskill_baseline.json`](mi308x_armA_noskill_baseline.json)
- Arm B Target 1 (`openkda_l2norm_bf16`, `6.639× / 1413.4 GB/s`): [`mi308x_armB_openkda_summary.json`](mi308x_armB_openkda_summary.json)
- Arm B Target 2 + E2E Serving (`qwen_rmsnorm_bf16`, `6.118× / 1450.1 GB/s`, E2E `+12.0% TPOT / +9.0% tok/s`): [`mi308x_armB_qwen_rmsnorm_e2e_summary.json`](mi308x_armB_qwen_rmsnorm_e2e_summary.json)
