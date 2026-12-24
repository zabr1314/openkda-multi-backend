---
name: amd-mi300x-gfx942
description: CDNA 3 hardware optimization skill for AMD Instinct MI300X (gfx942, 304 CUs, 192 GB HBM3, 256 MB MALL, 64 KB LDS, Wave64).
---

# AMD Instinct MI300X (`gfx942`, CDNA 3, Wave64) Kernel Optimization Skill

## Hardware Constants
- **Compute Units**: `304 CUs` across 8 XCDs (38 CUs/XCD); **Wave64** native (`warp_size = 64`).
- **Per-CU LDS (Shared Memory) Hard Cap**: **`65,536 bytes` (64 KB)** — identical hard ceiling to MetaX C550 and RDNA 3.5/4, so `BLOCK_N=64, num_stages>=2` on FP32/D=128 will spill or fail `OutOfResources`.
- **Memory Subsystem**: **`192 GB HBM3`** (`~5.3 TB/s` peak, ~3.5–4.2 TB/s practical streaming) + **`256 MB MALL` (Infinity Cache)**.
- **Matrix Core Units (MFMA)**: Native FP16/BF16/FP8/INT8/TF32-like MFMA (`16x16x16`, `32x32x8`).

## Critical CDNA 3 / Triton-ROCm Rules
1. **Wave64 thread-block hard bound (`num_warps <= 16`)**: `warp_size = 64` with `1,024` max threads/block means `num_warps=32` requests 2,048 threads and crashes at launch (`HIP invalid configuration`). Always cap `num_warps <= 16` (typically `4` or `8` for compute-bound MFMA kernels).
2. **Cold-MALL Benchmarking**: Flush **`512 MB`** (`2x` the 256 MB MALL) between timed iterations when evaluating memory-bound operators (KDA/GDN decode, LayerNorm, L2Norm, RMSNorm), otherwise 256 MB MALL hides HBM3 misses and exaggerates synthetic speedups.
3. **Triton-ROCm Specific Knobs**:
   - Pass `matrix_instr_nonkdim=16` for MFMA `16x16` tiling on attention / KDA / GDN chunk kernels (`BLOCK_M >= 64, BLOCK_N >= 32` for BF16/FP16).
   - Tune `waves_per_eu` (`1`, `2`, or `4`) to balance VGPR occupancy (512 VGPRs/SIMD on CDNA 3) against MFMA latency hiding.
   - Use `num_stages=2` (or `1` when LDS approaches 64 KB) and verify LDS usage via `rocprofv3`.
4. **XCD Spatial Locality (304 CUs = 8 XCDs)**:
   - Order 3-D grids so blocks sharing KV/state (same `(seq, head)` or `(batch, head)`) map to contiguous workgroup IDs and hit the same XCD L2 cache (4 MB L2 per XCD) before spilling to MALL.
   - Avoid launching tiny grids (`< 304` blocks) on bandwidth-bound kernels; split along `T` or `K/V` to saturate all 8 XCDs.
5. **Coalescing & Epilogue Fusion**:
   - Prefer `tl.math.exp2` with pre-scaled `q * (scale * log2(e))` over `tl.exp`.
   - Fuse gating (`softplus`, `sigmoid`, `exp`, `l2norm`) directly with linear-attention state updates to avoid extra HBM3 round-trips.
