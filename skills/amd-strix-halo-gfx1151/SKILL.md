---
name: amd-strix-halo-gfx1151
description: Hardware optimization skill for AMD Strix Halo (Ryzen AI Max+ 395, gfx1151, RDNA3.5, Unified LPDDR5X).
---

# AMD Strix Halo (`gfx1151`, RDNA 3.5) Kernel Design Skill

## Microarchitecture Facts
- **Compute Units**: 40 CUs (RDNA 3.5), native **Wave32** execution (`warp_size=32`), 64 KB LDS per CU.
- **Matrix Acceleration**: WMMA (`v_wmma_f32_16x16x16_bf16` / `fp16` / `int8`).
- **Memory Hierarchy (Critical Bottleneck)**: Unified CPU/GPU **LPDDR5X** (~256 GB/s aggregate bandwidth, shared with host CPU) + 32 MB MALL/L2.
- **Clocking**: Shared APU TDP/thermal envelope — static GPU clock locks (`rocm-smi`) are typically unsupported; always use paired ABBA timing and record live temperature/frequency telemetry.

## High-ROI Optimization Rules for SGLang on Strix Halo
1. **Eliminate intermediate memory traffic above all else**: Because 256 GB/s is ~1/13th of datacenter HBM3, every extra read/write pass (e.g., prefix KV gather copy in `extend_attention`, unfused `RMSNorm + gate + SiLU`) directly destroys latency.
2. **GQA Group Packing**: Pack all query heads of a KV head into each `BLOCK_M` tile so each K/V tile is loaded **once per KV group** rather than `group_size` times.
3. **64 KB LDS Budget**: Keep `num_stages` and `BLOCK_N` strictly within 64 KB LDS (`BLOCK_N=16/32`, `num_stages=2` for `head_dim=128`).
4. **Unified-Memory Safe Cache Flushing**: Cap cold-cache flush buffers at `<= 48 MB` (`1.5× MALL`) so benchmarks evict GPU cache lines without thrashing host OS pages.
5. **Profiling**: Use `rocprofv3 --kernel-trace --stats` (falling back to PyTorch Kineto HIP events) and inspect `L2CacheHit`, `FetchSize`, `WriteSize`, and achieved GB/s vs 256 GB/s roofline.
