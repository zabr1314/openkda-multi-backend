---
name: metax-c550-maca
description: Hardware-validated kernel optimization skill for MetaX 曦云 C550 64GB (MACA 3.9, Triton 3.6.0, 104 APs, 64KB SRAM/AP).
---

# MetaX C550 (`maca` arch 80, Wave64) Hardware-Validated Skill

## Empirically Verified Hardware Constants (MetaX C550 64GB, `sGPU-M: Disabled`)
- **APs / SMs**: `104` (`multi_processor_count = 104`), `warp_size = 64` (Wave64).
- **Per-AP Shared Memory Hard Cap**: **`65,536 bytes` (64 KB)** — verified directly via Triton 3.6.0 `OutOfResources` (`Required: 73728, Hardware limit: 65536`).
- **L2 Cache**: **`8 MB`** (`L2_cache_size = 8MB`); flush `32 MB` (`4x L2`) for cold-cache timing.
- **Measured Batched GEMM Roofline (`256 x 2048 x 2048 x 128`)**:
  - `FP32 (IEEE)`: **`33.9 TFLOPS`**
  - `FP32 (TF32 MMA)`: **`52.5 TFLOPS`**
  - `BF16 MMA`: **`155.6 TFLOPS`**
  - `FP16 MMA`: **`160.9 TFLOPS`**
- **Software Stack Verified**: Driver `3.100.1`, MACA `3.9.0.31`, PyTorch `2.10.0+metax3.9.0.8`, Triton `3.6.0`.

## Hard-Won Empirical Rules (Validated on `FlagGems-sglang#514` & `#515`)
1. **Never pass `input_precision="ieee"` on BF16/FP16 `tl.dot`**: Forces slow path; use `tl.dot(a, b, allow_tf32=False)` for native 16-bit matrix-unit acceleration. For `fp32` inputs where full fp32 exponent range is required, use `input_precision="tf32"` (~1.4x–1.55x faster than IEEE fp32 with `max_diff <= 4.8e-3`).
2. **Respect 64 KB Shared Memory & 2-Block Occupancy (`<= 32 KB`)**:
   - **BF16 `extend_attention` (`D=128`)**: `BLOCK_N=64, num_stages=2` overflows 64 KB SRAM, while `num_stages=1` degrades latency ~3.8x. **`BLOCK_N=16, num_stages=2`** yielded **`13.35x–13.84x`** vs generic (`#514`).
   - **FP32/TF32 `context_attention` (`D=128`)**: **`BLOCK_M=32, BLOCK_N=16, num_warps=2, num_stages=1`** with decoupled K/V keeps SRAM under 32 KB (unlocking 2 concurrent blocks/AP), achieving **4.41x** vs generic / **5.37x** official core geomean vs Torch Ref (`#515`).
   - **Large `head_dim=256`**: Generic kernels crash with `73728 > 65536`; `BLOCK_M=32, BLOCK_N=16` fits cleanly within 64 KB.
3. **Never carry 2-D pointer tensors (`k_ptrs += step`) across inner loops**: Holding `[BLOCK_N, BLOCK_D]` 64-bit pointer tiles live across loop iterations caused a **7.7x register-spill collapse** on `context_attention` (`19.6 ms -> 150.3 ms`). Recompute pointers from scalar `n0` inside the loop instead.
4. **Decouple K and V live ranges**: Load K -> `QK^T` -> online softmax -> load V -> `PV` instead of loading K and V together before `QK^T` (+10–12% on TF32, **+3.7x** on FP16 `BLOCK_M=64, BLOCK_N=32`).
5. **Prefer `acc = acc * alpha[:, None] + tl.dot(p, v)` over in-place `tl.dot(p, v, acc)`**: On MetaX Triton 3.6, separate accumulation overlaps vector rescaling with tensor-core MMA execution (**+10–56%** measured across shapes).
6. **Avoid redundant outer `for m_block` persistent loops when a flat grid suffices**: Wrapping a kernel in a dynamic outer `for` loop added **+42–58%** overhead on short sequences (`1x128`, `8x128`). Use a flat `(cdiv(max_input_len, BLOCK_M), H, B)` grid and eliminate per-call `b_seq_len.max().item()` host sync.
7. **Avoid `num_warps=8` on `D=128` `tl.dot` in Triton 3.6.0 MACA**: Empirically observed numerical corruption (`diff > 0.2`) on `extend_attention`; stick to `num_warps=2` or `4`.
8. **Coalesced `[BLOCK_N, BLOCK_D]` K loads + `tl.trans(k)`**: Consistently **1.25x–1.85x** faster than strided `[BLOCK_D, BLOCK_N]` loads.
9. **Keep masks inside pipelined loops & guard `int32` addressing**: Stripping masks inside `num_stages >= 2` loops can over-prefetch on ragged sequences; using `int32` index arithmetic guarded by `max_offset < 2^31 - 1` saves 2–3%.
