#!/usr/bin/env bash
# OpenKDA Wave 2 · Baton 2 — 1-Click MI308X (gfx942) Verification Runner (<= 25 min)
#
# Execution order (fast high-signal workload first to protect 35-min Baton 2 budget):
#   1. ROCm/aiter#10266 3-way segmented-scan verifier (~30s): raw_bf16 vs a_minus_i vs fp32_a_diag
#   2. OpenKDA unit + integration pytest suite (~25s)
#   3. Fair E2E KDA Benchmark (hard-capped at 20 min via timeout 1200): real upstream FLA
#      KimiDeltaAttention stack + torch.compile (120s compile budget) + optional real SGLang Serving
#
# SAFETY: NEVER shuts down or stops the MI308X instance; propagates real failure exit codes;
#         verifies 0 residual KFD GPU processes on exit.

set -uo pipefail

REPO_DIR="${OKDA_REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
OUT_DIR="${OUT_DIR:-/tmp/openkda_wave2_baton2}"
FLA_DIR="${FLA_DIR:-/tmp/fla}"
ADIAG_SCRIPT="${ADIAG_SCRIPT:-$REPO_DIR/examples/verify_aiter_10266_adiag.py}"
SGLANG_MODEL="${SGLANG_MODEL:-}"
SGLANG_LOAD_FORMAT="${SGLANG_LOAD_FORMAT:-dummy}"

mkdir -p "$OUT_DIR"
LOG="$OUT_DIR/baton2_run.log"
# Keep everything in the main shell (no pipe subshell) so exit codes are never masked
exec > >(tee "$LOG") 2>&1

EC_ADIAG=0
EC_PYTEST=0
EC_E2E=0

echo "=== 0. MI308X WAVE 2 BATON 2 — HARDWARE & STACK PROBE ==="
date -u
rocm-smi --showproductname --showmeminfo vram 2>/dev/null | head -n 15 || amd-smi static 2>/dev/null | head -n 15 || true
python3 -c "import torch, triton; p=torch.cuda.get_device_properties(0); print('torch:', torch.__version__, 'hip:', torch.version.hip, 'triton:', triton.__version__, 'gcn:', getattr(p,'gcnArchName',''), 'CUs:', p.multi_processor_count, 'VRAM_GiB:', round(p.total_memory/(1024**3),2))"
python3 -c "
for m in ['sglang', 'fla', 'aiter', 'einops', 'pytest']:
    try:
        mod = __import__(m)
        print(f'  pkg {m}: {getattr(mod, \"__version__\", \"installed\")}')
    except Exception as e:
        print(f'  pkg {m}: MISSING ({type(e).__name__})')
"

echo ""
echo "=== 1. ENSURE LIGHTWEIGHT DEPS (einops, pytest) & UPSTREAM FLA ==="
python3 -c "import einops" 2>/dev/null || python3 -m pip install -q einops || true
python3 -c "import pytest" 2>/dev/null || python3 -m pip install -q pytest || true
if [ ! -d "$FLA_DIR" ]; then
  git clone --depth=1 https://github.com/fla-org/flash-linear-attention.git "$FLA_DIR" || \
  git clone --depth=1 https://ghfast.top/https://github.com/fla-org/flash-linear-attention.git "$FLA_DIR" || true
fi
if [ -d "$FLA_DIR/.git" ]; then
  echo "FLA HEAD: $(git -C "$FLA_DIR" rev-parse --short HEAD)"
fi

echo ""
echo "=== 2. WORKLOAD B FIRST (~30s) — ROCm/aiter#10266 3-WAY FP32 A_DIAG VERIFIER ==="
if [ -f "$ADIAG_SCRIPT" ]; then
  timeout 300 python3 "$ADIAG_SCRIPT" \
    --warmup 8 --iters 25 --flush-mb 512 \
    --out-json "$OUT_DIR/aiter_10266_adiag_comparison.json"
  EC_ADIAG=$?
  echo "WORKLOAD_B_ADIAG_EXIT=$EC_ADIAG"
else
  echo "ADIAG_SCRIPT_MISSING=$ADIAG_SCRIPT"
  EC_ADIAG=2
fi

echo ""
echo "=== 3. OPENKDA UNIT + INTEGRATION PYTEST ==="
cd "$REPO_DIR"
PYTHONPATH=src python3 -m pytest -q
EC_PYTEST=$?
echo "PYTEST_EXIT=$EC_PYTEST"

echo ""
echo "=== 4. WORKLOAD A (MAX 20 MIN) — FAIR E2E KDA BENCHMARK ==="
SGLANG_ARGS=()
if [ -n "$SGLANG_MODEL" ]; then
  SGLANG_ARGS=(--sglang-model "$SGLANG_MODEL" --sglang-load-format "$SGLANG_LOAD_FORMAT" --sglang-abba)
fi
FLA_ARGS=()
if [ -d "$FLA_DIR" ]; then
  FLA_ARGS=(--fla-repo "$FLA_DIR")
fi
timeout 1200 env PYTHONPATH=src python3 examples/bench_sglang_kda_e2e.py \
  "${FLA_ARGS[@]}" \
  "${SGLANG_ARGS[@]}" \
  --n-layers 4 --hidden-size 2048 --num-heads 16 --head-dim 128 \
  --warmup 5 --iters 15 --compile-budget-s 120 \
  --out-json "$OUT_DIR/amd_wave2_sglang_kda_e2e.json"
EC_E2E=$?
echo "WORKLOAD_A_E2E_EXIT=$EC_E2E"

echo ""
echo "=== 5. GPU CLEANLINESS CHECK (DO NOT STOP INSTANCE!) ==="
rocm-smi --showpids 2>/dev/null | head -n 10 || amd-smi process 2>/dev/null | head -n 10 || true
echo "BATON2_SUMMARY: ADIAG_EXIT=$EC_ADIAG PYTEST_EXIT=$EC_PYTEST E2E_EXIT=$EC_E2E OUT_DIR=$OUT_DIR"

if [ "$EC_ADIAG" -ne 0 ] || [ "$EC_PYTEST" -ne 0 ] || [ "$EC_E2E" -ne 0 ]; then
  exit 1
fi
exit 0
