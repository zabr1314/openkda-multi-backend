---
name: rocm-profiling
description: AMD ROCm kernel profiling skill using rocprofv3 and HIP events to diagnose bandwidth, LDS, VGPR occupancy, and MFMA/WMMA bottlenecks across gfx1151, gfx1201, and gfx942.
---

# AMD ROCm Profiling Skill (`rocprofv3` + Roofline Feedback)

## 1. Quick Hardware-Counter Capture (`rocprofv3`)
Use `rocprofv3` (replaces legacy `rocprof` on ROCm 6.2+/7.x) to collect per-kernel timing and bottleneck counters without perturbing source code:

```bash
# Kernel dispatch & execution summary (JSON/CSV)
rocprofv3 --kernel-trace --stats --output-format json -o trace -- python3 bench_kernel.py

# Hardware PMC counters: memory traffic, L2/MALL hit rate, VALU/MFMA utilization
rocprofv3 --pmc SQ_WAVES VALUInsts SALUInsts VMEMRdInsts VMEMWrInsts LDSInsts \
  TCC_HIT TCC_MISS --output-format csv -o pmc_trace -- python3 bench_kernel.py
```

## 2. Interpreting Counters for Agentic Optimization Feedback

| Symptom in `rocprofv3` | Root Cause | Actionable Kernel Transformation |
| :--- | :--- | :--- |
| High `VMEMRdInsts` + low `TCC_HIT / (TCC_HIT + TCC_MISS)` | Uncoalesced global loads or poor XCD/L2 reuse | Transpose `K` load to coalesced `[BLOCK_N, BLOCK_D]` + `tl.trans(k)`; reorder grid `(M, H, B)` so blocks sharing KV co-locate on the same XCD/CU |
| Low active waves (`SQ_WAVES` / occupancy) + high VGPR spill | Too many live accumulators or coupled K/V tiles | Decouple K and V lifetimes (`load K -> QK -> softmax -> load V -> PV`); shrink `BLOCK_N` (e.g. `64 -> 32` or `16`); tune `waves_per_eu=2` |
| High `LDSInsts` / compile `OutOfResources (>65536B)` | Multi-stage software pipeline exceeds 64 KB LDS | Drop `num_stages` from `3/2 -> 2/1` or halve `BLOCK_N`; verify `head_dim=256` fallback |
| High kernel launch gap vs short kernel duration (`< 20 us`) | Launch overhead / host `.item()` sync | Eliminate `b_seq_len.max().item()` host sync; fuse elementwise gating/norm into producer kernel |
| High `VALUInsts` relative to MFMA/WMMA | Slow scalar/transcendental softmax or mask inside hot loop | Split unmasked interior vs masked boundary loops; replace `tl.exp` with `tl.math.exp2` + pre-scaled `q` |

## 3. Architecture-Specific Roofline Targets
- **Strix Halo (`gfx1151`, Unified LPDDR5X ~256 GB/s)**: Almost every decode & small-batch kernel is strictly memory-bandwidth bound; prioritize **fusion & eliminating intermediate writes** over FLOPS micro-tuning. Cap cold cache flush at `<= 48 MB`.
- **Radeon AI PRO R9700 (`gfx1201`, GDDR6 ~640 GB/s, 64 MB Infinity Cache)**: Flush `128 MB`; exploit Wave32 WMMA (`fp16/bf16/fp8`) and keep working sets resident in 64 MB L3.
- **Instinct MI300X / MI308X (`gfx942`, HBM3, 256 MB MALL, 64 KiB LDS)**: Flush `512 MB`; saturate all CUs (`304` on MI300X / `80` on MI308X) and cap `num_warps <= 16` (Wave64).
- **ROCm 7.2 `rocprofv3` Hardware Counter Block Limit (Live-Verified on `gfx942`)**: Requesting too many incompatible PMC blocks in a single `--pmc` pass can fail with `error code 38: Request exceeds the capabilities of the hardware to collect` and stall inside `rocprofv3_error_signal_handler`. Always collect small compatible groups (e.g. `--pmc FETCH_SIZE WRITE_SIZE` or single counters per pass) with a strict subprocess timeout, falling back to `--kernel-trace --stats --output-format csv` (which captures VGPR, SGPR, LDS, Scratch, Workgroup, Grid, and exact nanosecond timings cleanly).
