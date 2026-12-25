# OpenKDA: Open Multi-Backend Kernel Design Agent

> **Language**: **English** | [简体中文 (README_zh.md)](README_zh.md)  
> **ModelScope AI Hackathon Tour 2027 · Track 1.1 (`OpenKDA`)** & **Build on SGLang Hackathon (`OpenKDA-SGLang`)**  
> Extending [`NVlabs/kda`](https://github.com/NVlabs/kda) from NVIDIA-only CUDA (`nvidia-smi` / `pynvml` / `nvcc` / `ncu`) into a zero-`pynvml`, 4-architecture **Autonomous Multi-Backend Kernel Design Agent** with Stage 0 AST anti-cheat gating, child-subprocess isolated verification, hardware-skill injection, paired ABBA cold-cache benchmarking, and **zero-invasion lazy `sys.meta_path` SGLang/FLA runtime integration**.

## Supported Hardware Backends (Zero `pynvml` Dependency)
- **AMD ROCm (`AMDROCmBackend`)**:
  - **AMD Instinct MI300X / MI308X (`gfx942`, CDNA 3, 192 GiB HBM3, 256 MB MALL)** — `512 MB` cold-MALL flush, Wave64 (`num_warps <= 16`), 8-XCD grid locality — **hardware-in-the-loop validated live on ROCm 7.2.3!**
  - **AMD Strix Halo (`gfx1151`, RDNA 3.5, Unified LPDDR5X)** — unified-memory-safe `48 MB` flush cap, `amd-smi` / `rocm-smi` / `rocprofv3`, `triton_rocm` / `hip` / `tilelang_amd`
  - **AMD Radeon AI PRO R9700 (`gfx1201`, RDNA 4, 64 MB Infinity Cache)** — `128 MB` cold-cache flush, Wave32/WMMA scheduling
- **MetaX MACA (`MetaXMACABackend`)** — 曦云 C550 (`maca_80`, 64 GB HBM, 104 APs, 64 KB SRAM/AP, Wave64, `mx-smi` / `mcpti`) — **already hardware-in-the-loop validated end-to-end!**
- **Huawei Ascend NPU (`AscendNPUBackend`)** — Ascend 910B / 910C / 950 (`npu-smi`, `msprof`, 192 KB UB, `triton_ascend` / `tilelang_ascend`)
- **NVIDIA CUDA (`NVIDIACUDABackend`)** — Hopper / Blackwell / Ampere via pure CLI `nvidia-smi` + `ncu` (zero `pynvml` requirement)

---

## Architecture: 4-Layer Anti-Cheat Autonomous Kernel Loop

```text
  HardwareBackend (AMD ROCm / MetaX MACA / Ascend NPU / NVIDIA CUDA)
        │  detect_backend() + device_lock() + l2_flush_bytes() + skills/*/SKILL.md
        ▼
  EvolutionaryKernelAgent (src/openkda/agent/)
        │  OpenAI-compatible LLM (ModelScope / vLLM / SGLang / OpenAI) or ScriptedProposer
        ▼
  Stage 0 Static Gate (src/openkda/judge/static_gate.py)
        │  AST check BEFORE execution: blocks SDPA/torch.ops/flashinfer/flag_gems/subprocess/eval/prepare()
        │  and requires @triton.jit / @triton.autotune under `pure_triton` policy
        ▼
  Isolated Child-Subprocess Judge (src/openkda/judge/subprocess_judge.py + _worker.py)
        │  Sanitized env (strips API keys/tokens), start_new_session + SIGKILL process-group timeout
        │  Multi-seed (0, 1337, 2027) + read-only input mutation guard + input-alias guard
        │  + cross-call cached-storage reuse guard + max_rel_l2 degeneracy guard
        │  + Cold-L2 Paired ABBA (B1-C1-C2-B2) with 10% thermal-drift clamp + flock SHA-256 JSONL ledger
        ▼
  best_kernel.py + trajectory.jsonl + `openkda report --format md`
```

---

## Real-Silicon Hardware-in-the-Loop Evidence (AMD CDNA3 `gfx942` + MetaX C550 + NVIDIA A10)

### 1. Live AMD ROCm 7.2 CDNA3 (`AMD Instinct MI308X` / `gfx942`, 191.69 GiB HBM3, 80 CUs, `0x74b6` / `M3080202`)
Validated end-to-end on real AMD `gfx942` silicon (`torch 2.12.0+git6bbd260`, `HIP 7.2.53211`, `Triton 3.7.1`, `rocprofv3 1.1.0`, `512 MB` cold-MALL flush, `pytest` passing, live roofline `85.6 TFLOPS` FP16 / `77.6 TFLOPS` BF16 / `1902.4 GB/s` 1 GB HBM copy), with tamper-evident isolated child-subprocess ledgers strictly benchmarked against **real upstream `fla-org/flash-linear-attention` Triton kernels** (zero strawman eager baselines) in [`evidence/amd_gfx942_suite_ledger.jsonl`](evidence/amd_gfx942_suite_ledger.jsonl) and live `rocprofv3` hardware counters in [`evidence/amd_gfx942_rocprof_summary.json`](evidence/amd_gfx942_rocprof_summary.json):

| Operator / Workload (vs Real Upstream `fla` Triton) | Cold-512MB-MALL ABBA Geomean vs `fla` | vs FP32 Ref | Key Per-Shape & Hardware Findings |
| :--- | :---: | :---: | :--- |
| `kda_l2norm_fwd` (Gen-0 `seed`) | **1.10x** | **7.13x** | `T=65536, D=128`: **1.25x** (`473.1` vs `592.3 us`); non-pow2 `D=96` lagged at `0.97x` |
| `kda_l2norm_fwd` (Gen-1 `evolved`: `D=96` 64+32 split + Wave64 autotune) | **1.16x** | **7.46x** | **5/5 shapes beat upstream `fla`!** `D=96` jumped `0.97x ->` **1.17x** (`56.7` vs `66.1 us`); `T=65536`: **1.28x** (`466.9` vs `596.4 us`) |
| `fused_kda_gate` (`fla.ops.kda.gate.fused_kda_gate`) | **1.20x** | **4.40x** | `B=4, T=2048, H=32, K=128`: **1.62x** (`169.7` vs `275.2 us`); `T=512`: **1.49x**; non-pow2 `K=96`: **1.28x**; ABBA drift clamp verified live |
| `fused_rmsnorm_gated` (`fla.modules.norm.fused_norm_gate.rms_norm_gated`) | **1.12x** | **5.12x** | `decode T=64`: **1.58x** (`6.94` vs `10.96 us`); `prefill T=2048`: **1.25x**; non-pow2 `D=96`: **1.01x** |
| **Live `rocprofv3` Hardware Counters (`_kda_l2norm_rocm_kernel`)** | **`MEMORY_BANDWIDTH_BOUND`** | — | `FETCH_SIZE = 131,085 KB` -> **`1,179.9 GB/s`** read traffic (`avg=113.77 us`, `31` calls, `VGPR=20`, `SGPR=32`, `LDS=0 B`, `Scratch=0 B`, `WG=256`, `GridWGs=32768`) |
| Upstream `fla` `chunk_kda` & `chunk_gated_delta_rule` (`4×2048×16×128 bf16`) | **PASS** | — | `chunk_kda` fwd (`1862.9 us`) + bwd **PASS**; `chunk_gated_delta_rule` fwd (`1566.9 us`) **PASS** |

- **Offline Interactive Multi-Architecture Dashboard**: Pre-rendered from both verbatim ledgers + live `rocprofv3` counters at [`evidence/openkda_dashboard.html`](evidence/openkda_dashboard.html) (zero CDN deps).
- **Real Upstream PRs Verified on Silicon / ASan**:
  - AMD `gfx942` ROCm 7.2: [`ROCm/aiter#10264`](https://github.com/ROCm/aiter/pull/10264) (`MLA stage2 -inf NaN`: `3 failed -> 9 passed`), [`ROCm/aiter#10266`](https://github.com/ROCm/aiter/pull/10266) (`FlashKDA Triton slow decay`: `9.58e-3 / 4.16e-2 fail -> 89 passed`), [`triton-lang/triton#13418`](https://github.com/triton-lang/triton/pull/13418) (`HIPLauncher num_ctas` scratch), [`vllm-project/vllm#77685`](https://github.com/vllm-project/vllm/pull/77685) / [`#77686`](https://github.com/vllm-project/vllm/pull/77686).
  - KV Cache / PD Disaggregation (`vLLM-Ascend` Conductor): [`kvcache-ai/Mooncake#6909`](https://github.com/kvcache-ai/Mooncake/pull/6909) (`Fixes #6844`, sparse `device_extra_refs` fixing false 4,352-token prefix miss; ASan+UBSan `58/58` PASS, CI 4/4 green).

---

## SGLang / FLA Zero-Invasion Runtime Integration & Fair E2E Benchmarking

To deploy evolved AMD Wave64 Triton kernels directly into **SGLang** and **FLA (`KimiDeltaAttention`)** without modifying upstream inference-engine source code or breaking forked worker processes:

- **Lazy `sys.meta_path` Hook (`src/openkda/integrations/sglang_kda_patch.py`)**: `write_sglang_sitecustomize()` generates a pure-stdlib `sitecustomize.py` that intercepts target module loads (`sglang.kernels.ops.attention.fla.*`, `sglang.srt.layers.attention.fla.*`, `fla.modules.norm.*`, `fla.ops.kda.*`) lazily — **never importing `torch` at Python startup** (fork-safe for SGLang worker pools, PEP 660 editable-install compatible). Automatically respects SGLang (`y`) vs FLA (`(y, rstd)`) return contracts and routes ineligible shapes/autograd tensors back to the upstream kernel.
- **Fair Single-Script E2E Benchmark (`examples/bench_sglang_kda_e2e.py`)**: Benchmarks real upstream FLA `KimiDeltaAttention` (Eager vs `torch.compile(mode="default")` with equal warmup/iters & parity check vs OpenKDA Wave64 Triton patched) plus optional live `sglang.bench_one_batch_server` A/B toggle, emitting strict RFC 8259 JSON (`allow_nan=False`).
- **`ROCm/aiter#10266` 3-Way Precision & Latency Verifier (`examples/verify_aiter_10266_adiag.py`)**: Compares `raw_bf16` vs PR `#10266` (`a_minus_i`) vs candidate `fp32_a_diag` (`512 B/seg/head`, `0.78%` of `A_seg`) across 5 mathematical regimes (including `#10083` slow decay and Copilot `#discussion_r5053226182` strong decay `A=2^-10` & `h0=1003.0`, **9/9 CPU dry-run assertions PASS**; kernel-only paired ABBA GPU timing ready for MI308X Wave 2 via `scripts/mi308x_wave2_baton2.sh`).

### 2. Live MetaX C550 64 GB (`maca_80`) & NVIDIA A10 24 GB (`sm_86`)
`OpenKDA`'s hardware-agnostic backend layer and anti-cheat cold-L2 ABBA judge have also been validated live on full physical **MetaX C550 64 GB** (`sGPU-M: Disabled`, Driver `3.100.1`, MACA `3.9.0.31`, PyTorch `2.10.0+metax3.9.0.8`, Triton `3.6.0`, [`evidence/metax_c550_ledger.jsonl`](evidence/metax_c550_ledger.jsonl)) and **NVIDIA A10 24 GB** (`CUDA 12.8`, `pytest 28/28 passed`), producing open upstream PRs:

| Operator / Scope | Upstream PR | Shapes / Tests Passed | Cold-L2 ABBA Ledger (vs Generic / vs Ref) | Official Warm-Cache Suite vs Torch Ref |
| :--- | :--- | :---: | :---: | :---: |
| `extend_attention` (`bf16`) | [`flagos-ai/FlagGems-sglang#514`](https://github.com/flagos-ai/FlagGems-sglang/pull/514) | 7/7 (+14 edge) | **6.48x** vs generic (**13.35x** max) / **13.27x** vs ref | **20.22x** (7 shapes; beats MTT S5000 19.58x) |
| `context_attention` (`fp32`) | [`flagos-ai/FlagGems-sglang#515`](https://github.com/flagos-ai/FlagGems-sglang/pull/515) | 10/10 (+16 edge) | **2.37x** vs generic (**4.41x** max) / **5.64x** vs ref | **5.37x** core 6 (was 1.59x) / **9.45x** all 10 |
| Full MetaX MACA backend (KDA + GDN + Wave64) | [`fla-org/flash-linear-attention#2311`](https://github.com/fla-org/flash-linear-attention/pull/2311) | 25 files, 8 KDA fwd+bwd kernels + GDN + L2Norm | `chunk_kda fwd`: **55.10x** vs eager FP32 PyTorch ref (`3.63 ms` on `4×2048×16×128 bf16`) | Also fixes 3 shared Wave64/64KB-LDS bugs benefiting AMD MI300X |

> Note: `openkda report --ledger evidence/metax_c550_ledger.jsonl --format md` prints the 32 MB cold-L2 ABBA ledger values (`6.48x / 13.27x` and `2.37x / 5.64x`). Official FlagGems comprehensive benchmarks run warm-cache without L2 flushing (`20.22x` and `9.45x`).
> Platform support: Linux & macOS (POSIX `fcntl.flock` and `os.killpg` process-group isolation).

---

## Repository Structure

```text
openkda-multi-backend/
├── src/openkda/
│   ├── backends/
│   │   ├── base.py             # HardwareBackend protocol, DeviceInfo, LanguageProfile, ProfilerPlan
│   │   ├── amd_rocm.py         # AMDROCmBackend (gfx1151 / gfx1201 / gfx942, amd-smi/rocm-smi, rocprofv3)
│   │   ├── metax_maca.py       # MetaXMACABackend (mx-smi, 64KB SRAM & 8MB L2 rules)
│   │   ├── ascend_npu.py       # AscendNPUBackend (npu-smi, msprof, 192KB UB)
│   │   ├── nvidia_cuda.py      # NVIDIACUDABackend (CLI nvidia-smi & ncu, zero pynvml)
│   │   ├── locks.py            # Cross-process POSIX flock accelerator lease
│   │   └── registry.py         # Zero-pynvml deterministic multi-vendor detection
│   ├── judge/
│   │   ├── static_gate.py      # Stage 0 AST static anti-cheat gate (blocks shortcuts & fake decorators)
│   │   ├── isolated_judge.py   # Accuracy, rel-L2, mutation/alias/storage-reuse guards, ABBA drift guard, flock JSONL
│   │   ├── subprocess_judge.py # Parent-side sanitized child-subprocess runner with process-group SIGKILL timeout
│   │   └── _worker.py          # Disposable child evaluation worker (`python -m openkda.judge._worker`)
│   ├── agent/
│   │   ├── llm_client.py       # Zero-dep stdlib OpenAI-compatible HTTP proposer + ScriptedProposer
│   │   └── evolver.py          # Autonomous multi-generation evolutionary kernel search agent
│   ├── integrations/
│   │   └── sglang_kda_patch.py # Fork-safe lazy sys.meta_path SGLang/FLA Triton patch & Wave64 kernels
│   ├── profilers/
│   │   └── rocprof.py          # AMD rocprofv3 CSV/PMC counter parser & bottleneck advisor
│   ├── reporting.py            # Markdown & zero-dep offline HTML dashboard generator
│   ├── skills.py               # Hardware-aware SKILL.md discovery & prompt auto-injector
│   └── cli.py                  # `openkda detect | judge | evolve | profile | report`
├── skills/
│   ├── amd-strix-halo-gfx1151/SKILL.md
│   ├── amd-r9700-gfx1201/SKILL.md
│   ├── amd-mi300x-gfx942/SKILL.md
│   ├── rocm-profiling/SKILL.md
│   └── metax-c550-maca/SKILL.md
├── examples/
│   ├── tasks/
│   │   ├── kda_l2norm_spec.py           # Real-upstream KDA L2-Norm (`fla` / PyTorch, zero strawmen)
│   │   ├── kda_l2norm_seed.py           # Pure-Triton Gen-0 seed kernel
│   │   ├── kda_l2norm_evolved.py        # AMD gfx942 D=96 split + autotuned Wave64 candidate
│   │   ├── fused_kda_gate_spec.py       # Real-upstream Fused KDA Decay Gate (`fla.ops.kda.gate`)
│   │   ├── fused_kda_gate_seed.py       # Pure-Triton KDA gate kernel
│   │   ├── fused_rmsnorm_gated_spec.py  # Real-upstream SGLang/KDA Fused RMSNorm * SiLU
│   │   └── fused_rmsnorm_gated_seed.py  # Pure-Triton single-pass RMSNorm+SiLU kernel
│   ├── bench_sglang_kda_e2e.py   # Fair E2E FLA (eager vs torch.compile vs OpenKDA) + SGLang server A/B
│   ├── verify_aiter_10266_adiag.py # ROCm/aiter#10266 3-way precision (5 regimes) + ABBA kernel verifier
│   ├── run_metax_c550_judge.py   # Live C550 OpenKDA judge driver
│   ├── run_amd_mi300x_judge.py   # Live AMD ROCm subprocess judge & optional evolutionary search driver
│   └── run_amd_mi300x_suite.py   # 3-operator SGLang/KDA AMD ROCm suite + rocprofv3 + HTML dashboard
├── scripts/
│   └── mi308x_wave2_baton2.sh    # One-click MI308X Wave 2 E2E + aiter#10266 verification runner
├── evidence/
│   ├── amd_gfx942_suite_ledger.jsonl   # Verbatim 3-op SGLang/KDA AMD MI308X (gfx942) ledger vs real FLA
│   ├── amd_gfx942_rocprof_summary.json # Verbatim live rocprofv3 PMC (FETCH_SIZE -> 1179.9 GB/s) diagnosis
│   ├── amd_mi300x_ledger.jsonl         # Initial AMD gfx942 (192 GiB) kda_l2norm_fwd ledger
│   ├── metax_c550_ledger.jsonl         # Tamper-evident real-silicon MetaX C550 (64 GB) ledger
│   └── openkda_dashboard.html          # Pre-rendered offline multi-architecture HTML dashboard
└── tests/                      # 43 zero-dependency CPU unit & integration tests (GitHub Actions CI 3/3 green)
```

## Quickstart

### 1. Run full unit, anti-cheat, subprocess-isolation & loopback-LLM tests (zero GPU required)
```bash
pip install -e ".[dev]"
pytest -v
```

### 2. CLI Commands
```bash
# Detect hardware backend without pynvml
openkda detect --json

# Judge a candidate kernel in an isolated child subprocess
openkda judge \
  --spec examples/tasks/kda_l2norm_spec.py \
  --candidate examples/tasks/kda_l2norm_seed.py \
  --policy pure_triton \
  --ledger evidence/run_ledger.jsonl

# Run autonomous LLM evolutionary kernel search (ModelScope / vLLM / OpenAI compatible)
OPENKDA_API_BASE=https://api-inference.modelscope.cn/v1 \
OPENKDA_API_KEY=... \
OPENKDA_MODEL=Qwen/Qwen3-Coder-480B-A35B-Instruct \
openkda evolve \
  --spec examples/tasks/kda_l2norm_spec.py \
  --seed-kernel examples/tasks/kda_l2norm_seed.py \
  --out-dir runs/kda_l2norm \
  --generations 6

# Diagnose AMD rocprofv3 kernel traces & PMC counters into actionable LLM feedback
openkda profile --input path/to/rocprof_out --backend amd_rocm

# Render combined multi-architecture ledgers + live rocprofv3 diagnosis as offline HTML dashboard
openkda report \
  --ledger evidence/amd_gfx942_suite_ledger.jsonl \
  --ledger evidence/metax_c550_ledger.jsonl \
  --rocprof evidence/amd_gfx942_rocprof_summary.json \
  --format html \
  --out evidence/openkda_dashboard.html
```

### 3. Run live MetaX C550 or AMD CDNA3 (`gfx942`) / ROCm verification
```bash
# MetaX C550 (against upstream FlagGems-sglang)
PYTHONPATH=src python3 examples/run_metax_c550_judge.py \
  --flaggems-repo /path/to/FlagGems-sglang \
  --ops extend_attention context_attention \
  --ledger evidence/metax_c550_ledger.jsonl

# AMD gfx942 / Strix Halo / R9700 3-op SGLang/KDA suite + live rocprofv3 + HTML dashboard
PYTHONPATH=src python3 examples/run_amd_mi300x_suite.py \
  --fla-repo /path/to/flash-linear-attention \
  --out-dir evidence/amd_suite

# One-click MI308X Wave 2 E2E FLA/SGLang benchmark + ROCm/aiter#10266 3-way verifier
bash scripts/mi308x_wave2_baton2.sh

# CPU dry-run of ROCm/aiter#10266 3-way precision proof (zero GPU required, 9/9 assertions)
python3 examples/verify_aiter_10266_adiag.py --cpu-dry-run --out-json /tmp/aiter_10266_cpu.json
```

## Roadmap (ModelScope AI Hackathon Tour 2027 · Track 1.1 & Build on SGLang)
- [x] Decouple `NVlabs/kda` NVIDIA/CUDA primitives into 4-vendor `HardwareBackend` protocol (AMD ROCm, MetaX MACA, Ascend NPU, NVIDIA CUDA — zero `pynvml`)
- [x] Build Stage 0 AST static gate + isolated child-subprocess anti-cheat judge (multi-seed, input mutation, alias, cached-storage reuse, `max_rel_l2`, SIGKILL timeout, 10% ABBA drift guard, `flock` SHA-256 JSONL)
- [x] Build autonomous `EvolutionaryKernelAgent` + pure-stdlib OpenAI-compatible proposer + hardware `SKILL.md` injector + `rocprofv3` hardware counter bottleneck advisor + offline HTML dashboard (`openkda` CLI + 43/43 GitHub Actions CI)
- [x] Ship fork-safe lazy `sys.meta_path` SGLang/FLA runtime patch (`openkda.integrations.sglang_kda_patch`), fair `torch.compile` E2E KDA benchmark, and `ROCm/aiter#10266` 3-way precision/ABBA verifier
- [x] End-to-end real-silicon validation on **AMD CDNA3 `gfx942` (192 GiB, ROCm 7.2.3)**, **MetaX C550 (64 GB)**, and **NVIDIA A10 (24 GB)**
- [ ] Live MI308X Wave 2 E2E SGLang/FLA capture + Strix Halo (`gfx1151`) & Radeon AI PRO R9700 (`gfx1201`) / W7900D optimization loop (pending hardware provisioning)

## AI Systems Lab Ecosystem

- **Domestic Mirror (GitCode, No-VPN)**: [gcw_jEmkCup3/openkda-multi-backend](https://gitcode.com/gcw_jEmkCup3/openkda-multi-backend)
- **Verifiable Upstream Proof Portfolio (Multi-Architecture PRs across `ROCm/aiter`, `vLLM`, `Triton`, `FLA`, `Mooncake`, `FlagGems`, `vLLM-metax`)**: [github.com/zabr1314](https://github.com/zabr1314)
- **Parent Multi-Chip Flagship (`20/20` Anti-Cheat Gauntlet + `6` Hardware `SKILL.md`)**: [`KernelForge v0.8.0` (`ascend-kernel-forge`)](https://github.com/zabr1314/ascend-kernel-forge) ([GitCode Mirror](https://gitcode.com/gcw_jEmkCup3/ascend-kernel-forge))
- **Sibling Projects**: [`ascend-pdl-rmsnorm-linear`](https://github.com/zabr1314/ascend-pdl-rmsnorm-linear) (Huawei Ascend 910B4 Dual-Stream PDL vs MIX) · [`DualPolarMuon`](https://github.com/zabr1314/DualPolarMuon) (Post-Muon LLM Pretraining, 128 A100 runs) · [`gpumode-ai-kernels`](https://github.com/zabr1314/gpumode-ai-kernels) (NVIDIA GPU MODE Peak 16/32 `#1`)

## License
Apache-2.0
