# OpenKDA: Open Multi-Backend Kernel Design Agent

> **ModelScope AI Hackathon Tour 2027 · Track 1.1 (`面向 AMD 的开源多后端 Kernel Design Agent (OpenKDA)`)**  
> Extending [`NVlabs/kda`](https://github.com/NVlabs/kda) from NVIDIA-only CUDA (`nvidia-smi` / `pynvml` / `nvcc` / `ncu`) into a clean, hardware-agnostic **Multi-Backend Kernel Design Agent** with anti-reward-hacking hardware-in-the-loop verification.

## Target Hardware Backends
- **AMD Strix Halo (`gfx1151`, RDNA 3.5, Unified LPDDR5X)** — primary Track 1.1 target (unified-memory-safe cache flush, `amd-smi` / `rocm-smi` / `rocprofv3`, `triton_rocm` / `hip` / `tilelang_amd`)
- **AMD Radeon AI PRO R9700 (`gfx1201`, RDNA 4, 64 MB Infinity Cache)** — advanced validation target (`128 MB` cold-cache flush, Wave32/WMMA scheduling)
- **AMD Instinct MI300X (`gfx942`, CDNA 3, 192 GB HBM3)** — datacenter ROCm validation bridge
- **MetaX 曦云 C550 (`maca_80`, 64 GB HBM, 104 APs, 64 KB SRAM/AP)** — **already hardware-in-the-loop validated end-to-end!**

---

## Real-Silicon Hardware-in-the-Loop Evidence (MetaX C550 64 GB)

Before AMD Strix Halo / R9700 event hardware is provisioned, the full `OpenKDA` backend abstraction (`MetaXMACABackend`, zero `pynvml`/`nvidia-smi`) + anti-cheat isolated judge (`run_abba_judge`, 32 MB cold-L2 flush, read-only input mutation guard, SHA-256 provenance, paired ABBA timing) has been validated live on full physical **MetaX C550 64 GB** (`sGPU-M: Disabled`, Driver `3.100.1`, MACA `3.9.0.31`, PyTorch `2.10.0+metax3.9.0.8`, Triton `3.6.0`).

Two upstream SGLang Triton attention PRs produced through this loop are already open on `flagos-ai/FlagGems-sglang`, with tamper-evident real-silicon proof in [`evidence/metax_c550_ledger.jsonl`](evidence/metax_c550_ledger.jsonl):

| Operator | Upstream PR | Shapes Passed | Cold-L2 ABBA vs Generic (Geomean / Max) | Official Comprehensive Geomean vs Torch Ref |
| :--- | :--- | :---: | :---: | :---: |
| `extend_attention` (`bf16`) | [`flagos-ai/FlagGems-sglang#514`](https://github.com/flagos-ai/FlagGems-sglang/pull/514) | 7/7 (+14 edge) | **6.48x** all / **13.35x** max (`B=8, N=2048`) | **20.22x** (7 shapes; beats MTT S5000 19.58x) |
| `context_attention` (`fp32`) | [`flagos-ai/FlagGems-sglang#515`](https://github.com/flagos-ai/FlagGems-sglang/pull/515) | 10/10 (+16 edge) | **2.37x** all / **4.41x** max (`B=64, S=2048`) | **5.37x** core 6 (was 1.59x) / **9.45x** all 10 |

---

## Repository Structure

```text
openkda-multi-backend/
├── src/openkda/
│   ├── backends/
│   │   ├── base.py          # HardwareBackend protocol, DeviceInfo, LanguageProfile, ProfilerPlan
│   │   ├── amd_rocm.py      # AMDROCmBackend (gfx1151 / gfx1201 / gfx942, amd-smi/rocm-smi, rocprofv3)
│   │   ├── metax_maca.py    # MetaXMACABackend (mx-smi, 64KB SRAM & 8MB L2 rules)
│   │   └── registry.py      # Zero-pynvml automatic backend detection
│   └── judge/
│       └── isolated_judge.py # Anti-cheat mutation/NaN guard, SHA-256 provenance, cold-L2 ABBA JSONL ledger
├── skills/
│   ├── amd-strix-halo-gfx1151/SKILL.md
│   ├── amd-r9700-gfx1201/SKILL.md
│   └── metax-c550-maca/SKILL.md      # Hardware-validated C550 roofline & Triton 3.6 compiler laws
├── examples/
│   └── run_metax_c550_judge.py       # Live C550 OpenKDA judge driver
├── evidence/
│   └── metax_c550_ledger.jsonl       # Tamper-evident real-silicon C550 verification ledger
└── tests/
    └── test_openkda.py               # 6/6 unit & anti-cheat tests (verified on Mac + MetaX C550)
```

## Quickstart

### Run unit & anti-cheat tests (CPU or GPU)
```bash
PYTHONPATH=src pytest -v
```
On GPU hosts with PyTorch (`MetaX C550`, `AMD ROCm`), all **6/6 tests** pass (including input-mutation anti-cheat detection and JSONL ledger emission).

### Run live MetaX C550 judge
```bash
PYTHONPATH=src python3 examples/run_metax_c550_judge.py \
  --flaggems-repo /path/to/FlagGems-sglang \
  --ops extend_attention context_attention \
  --ledger evidence/metax_c550_ledger.jsonl
```

## Roadmap (ModelScope AI Hackathon Tour 2027 · Track 1.1)
- [x] Decouple `NVlabs/kda` NVIDIA/CUDA primitives into `HardwareBackend` protocol (`AMDROCmBackend`, `MetaXMACABackend`)
- [x] Build anti-reward-hacking isolated judge with cold-L2 paired ABBA timing & JSONL evidence ledger
- [x] End-to-end non-NVIDIA real-silicon validation on 64 GB MetaX C550 (`#514` + `#515`)
- [ ] Live ROCm validation on AMD MI300X (`gfx942`) via ModelScope × AMD Developer Program
- [ ] Live Strix Halo (`gfx1151`) & Radeon AI PRO R9700 (`gfx1201`) kernel optimization + `rocprofv3` profiling loop
- [ ] Full agentic search loop integration & reproducible evaluation report on GitHub + ModelScope Hub

## License
Apache-2.0
