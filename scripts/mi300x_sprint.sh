#!/usr/bin/env bash
set -uo pipefail

REPO_DIR="${OKDA_REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
OUT_DIR="${OUT_DIR:-$REPO_DIR/evidence/mi300x_run}"
mkdir -p "$OUT_DIR"
LOG="$OUT_DIR/mi300x_full_log.txt"
LEDGER="$OUT_DIR/amd_mi300x_ledger.jsonl"

{
  echo "=== 1. AMD MI300X ENVIRONMENT PROBE ==="
  date -u
  which amd-smi rocm-smi rocminfo rocprofv3 hipcc || true
  amd-smi static --asic --json 2>/dev/null | head -n 40 || rocm-smi --showproductname --showmeminfo vram 2>/dev/null || true
  python3 -c "import torch, triton; p=torch.cuda.get_device_properties(0); print('torch:', torch.__version__, 'hip:', torch.version.hip, 'triton:', triton.__version__, 'dev:', p.name, 'gcn:', getattr(p,'gcnArchName',''), 'CUs:', p.multi_processor_count, 'VRAM_GB:', round(p.total_memory/1e9,1), 'warp:', p.warp_size)"

  echo ""
  echo "=== 2. OPENKDA CLI DETECT + FULL PYTEST ==="
  cd "$REPO_DIR"
  python3 -m pip install -q pytest || true
  PYTHONPATH=src python3 -m openkda.cli detect --json
  PYTHONPATH=src pytest -v

  echo ""
  echo "=== 3. CLONE REAL UPSTREAM FLA BASELINE (flash-linear-attention) ==="
  if [ ! -d /tmp/fla ]; then
    git clone --depth=1 https://github.com/fla-org/flash-linear-attention.git /tmp/fla || true
  fi

  echo ""
  echo "=== 4. OPENKDA LIVE SUBPROCESS ANTI-CHEAT JUDGE VS REAL UPSTREAM BASELINE ==="
  FLA_ARG=""
  if [ -d /tmp/fla ]; then
    FLA_ARG="--fla-repo /tmp/fla"
  fi
  PYTHONPATH=src python3 examples/run_amd_mi300x_judge.py \
    --warmup 6 --iters 15 --ledger "$LEDGER" $FLA_ARG

  echo ""
  echo "=== 5. OPENKDA MARKDOWN LEADERBOARD ==="
  PYTHONPATH=src python3 -m openkda.cli report --ledger "$LEDGER" --format md || true

  echo ""
  echo "=== 6. FLA (flash-linear-attention) MI300X KDA & GDN PROBE ==="
  if [ -d /tmp/fla ]; then
    PYTHONPATH=/tmp/fla python3 - <<'PY'
import traceback, torch
try:
    from fla.utils.hardware import IS_AMD, get_device_arch, get_all_max_shared_mem, check_shared_mem
    print("FLA hardware:", dict(IS_AMD=IS_AMD, arch=get_device_arch(), smem=get_all_max_shared_mem(), smem_default=check_shared_mem(), smem_ampere=check_shared_mem("ampere")))
except Exception:
    traceback.print_exc()

def bench(fn, warmup=3, iters=10):
    for _ in range(warmup): fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(iters):
        s.record(); fn(); e.record(); torch.cuda.synchronize()
        ts.append(s.elapsed_time(e) * 1000.0)
    ts.sort()
    return ts[len(ts)//2]

try:
    from fla.ops.kda import chunk_kda
    B, T, H, K, V = 4, 2048, 16, 128, 128
    q = torch.randn(B, T, H, K, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(B, T, H, K, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(B, T, H, V, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    g = -torch.rand(B, T, H, K, device="cuda", dtype=torch.float32, requires_grad=True)
    beta = torch.sigmoid(torch.randn(B, T, H, device="cuda", dtype=torch.bfloat16)).requires_grad_(True)
    o, _ = chunk_kda(q, k, v, g, beta)
    t_fwd = bench(lambda: chunk_kda(q, k, v, g, beta))
    print(f"FLA chunk_kda fwd (4x2048x16x128 bf16): PASS | {t_fwd:.1f} us")
    try:
        o.sum().backward()
        torch.cuda.synchronize()
        print("FLA chunk_kda bwd (4x2048x16x128 bf16): PASS")
    except Exception as exc:
        print("FLA chunk_kda bwd FAIL:", repr(exc))
except Exception:
    traceback.print_exc()

try:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    B, T, H, K, V = 4, 2048, 16, 128, 128
    q = torch.randn(B, T, H, K, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(B, T, H, K, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(B, T, H, V, device="cuda", dtype=torch.bfloat16)
    g = -torch.rand(B, T, H, device="cuda", dtype=torch.float32)
    beta = torch.sigmoid(torch.randn(B, T, H, device="cuda", dtype=torch.bfloat16))
    o, _ = chunk_gated_delta_rule(q, k, v, g, beta)
    t_gdn = bench(lambda: chunk_gated_delta_rule(q, k, v, g, beta))
    print(f"FLA chunk_gated_delta_rule fwd (4x2048x16x128 bf16): PASS | {t_gdn:.1f} us")
except Exception:
    traceback.print_exc()
PY
  fi

  echo ""
  echo "===LEDGER_BEGIN==="
  cat "$LEDGER" 2>/dev/null || true
  echo "===LEDGER_END==="
  echo "MI300X_SPRINT_COMPLETE"
} 2>&1 | tee "$LOG"
