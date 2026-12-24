---
name: amd-r9700-gfx1201
description: Hardware optimization skill for AMD Radeon AI PRO R9700 (gfx1201, RDNA 4, 32GB GDDR6, 64MB Infinity Cache).
---

# AMD Radeon AI PRO R9700 (`gfx1201`, RDNA 4) Kernel Design Skill

## Microarchitecture Facts
- **Compute Units**: 64 CUs (RDNA 4), native **Wave32**, 64 KB LDS per CU.
- **Matrix Acceleration**: Enhanced RDNA 4 WMMA supporting **FP16, BF16, FP8, INT8** with 2× matrix throughput over RDNA 3.
- **Memory Hierarchy**: 32 GB GDDR6 (~640 GB/s) + **64 MB Infinity Cache (L3)**.

## High-ROI Optimization Rules for SGLang on R9700
1. **Exploit 64 MB Infinity Cache**: Keep quantized KV metadata, small MoE router tables, and head weights resident in L3; flush `128 MB` (`2× L3`) in cold-cache benchmarks to prevent inflated cache-hit numbers.
2. **64 KB LDS Pipelining**: Use `BLOCK_N=16/32` with `num_stages=2` for `head_dim=128` attention kernels and coalesced 128-bit `[BLOCK_N, BLOCK_D]` loads + `tl.trans(k)`.
3. **RDNA 4 FP8 / BF16 WMMA**: Prefer native 16-bit/8-bit `tl.dot(..., allow_tf32=False)` with FP32 accumulators and `tl.math.exp2` online softmax; never force `input_precision="ieee"` on 16-bit paths.
4. **Profiling**: Run `rocprofv3 --kernel-trace --stats` and measure both GDDR6 bandwidth and WMMA ALU utilization.
