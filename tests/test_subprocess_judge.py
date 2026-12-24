# Copyright 2026 OpenKDA Contributors
# SPDX-License-Identifier: Apache-2.0

"""Real child-subprocess isolated judge tests covering all 6 cheat/fault vectors."""

from __future__ import annotations

import json
from pathlib import Path

from openkda.judge.subprocess_judge import build_sanitized_env, run_subprocess_judge

TASK_SPEC_CODE = """
import math
import random

OP_NAME = "vec_l2norm_cpu"
ATOL = 1e-3
RTOL = 1e-3
MAX_REL_L2 = 0.05
ALLOWED_MUTATED_INDICES = ()

SHAPES = (
    ("n=64", {"n": 64}),
    ("n=128", {"n": 128}),
)

def make_inputs(cfg, seed, device):
    rng = random.Random(seed + cfg["n"])
    return ([rng.uniform(-2.0, 2.0) for _ in range(cfg["n"])],)

def reference_fn(x):
    norm = math.sqrt(sum(v * v for v in x) + 1e-6)
    return [v / norm for v in x]

def baseline_fn(x):
    # Slightly slower pure-Python baseline doing two passes
    sq = [v * v for v in x]
    s = 0.0
    for val in sq:
        s += val
    inv = 1.0 / math.sqrt(s + 1e-6)
    out = []
    for v in x:
        out.append(v * inv)
    return out
"""


def _write_spec(tmp_path: Path) -> Path:
    spec = tmp_path / "task_spec.py"
    spec.write_text(TASK_SPEC_CODE, encoding="utf-8")
    return spec


def test_sanitized_env_strips_secrets(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("OPENKDA_API_KEY", "sk-secret-value")
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_super_secret")
    monkeypatch.setenv("OPENKDA_SAFE_VAR", "ok")
    env = build_sanitized_env(sandbox_dir=tmp_path)
    assert "OPENKDA_API_KEY" not in env
    assert "GITHUB_TOKEN" not in env
    assert env["OPENKDA_SAFE_VAR"] == "ok"
    assert env["HOME"] == str(tmp_path)


def test_subprocess_judge_valid_candidate_and_locked_ledger(tmp_path: Path):
    spec = _write_spec(tmp_path)
    cand = tmp_path / "valid_cand.py"
    cand.write_text(
        "import math\n"
        "def run(x):\n"
        "    inv = 1.0 / math.sqrt(sum(v * v for v in x) + 1e-6)\n"
        "    return [v * inv for v in x]\n",
        encoding="utf-8",
    )
    ledger = tmp_path / "ledger.jsonl"
    report = run_subprocess_judge(
        spec_path=spec,
        candidate_path=cand,
        policy="permissive",
        seeds=(0, 1337, 2027),
        warmup=1,
        iters=5,
        timeout_s=20.0,
        ledger_path=ledger,
    )
    assert report.all_passed is True
    assert report.isolation_mode == "subprocess"
    assert report.seeds_verified == (0, 1337, 2027)
    assert len(report.results) == 2
    assert len(report.candidate_sha256) == 64
    rows = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 1
    assert rows[0]["all_passed"] is True
    assert rows[0]["isolation_mode"] == "subprocess"


def test_subprocess_judge_catches_input_mutation_cheat(tmp_path: Path):
    spec = _write_spec(tmp_path)
    cand = tmp_path / "cheat_mutate.py"
    cand.write_text(
        "import math\n"
        "def run(x):\n"
        "    inv = 1.0 / math.sqrt(sum(v * v for v in x) + 1e-6)\n"
        "    out = [v * inv for v in x]\n"
        "    x[0] = 42.0\n"
        "    return out\n",
        encoding="utf-8",
    )
    report = run_subprocess_judge(
        spec_path=spec, candidate_path=cand, policy="permissive", seeds=(0, 1337), warmup=1, iters=3
    )
    assert report.all_passed is False
    assert "mutated" in report.failure_summary


def test_subprocess_judge_catches_input_alias_cheat(tmp_path: Path):
    spec = tmp_path / "id_spec.py"
    spec.write_text(
        "OP_NAME = 'id_op'\n"
        "SHAPES = (('n=8', {'n': 8}),)\n"
        "def make_inputs(cfg, seed, device):\n"
        "    return ([float(seed + i + 1) for i in range(cfg['n'])],)\n"
        "def baseline_fn(x):\n"
        "    return [v for v in x]\n",
        encoding="utf-8",
    )
    cand = tmp_path / "cheat_alias.py"
    cand.write_text("def run(x):\n    return x\n", encoding="utf-8")
    report = run_subprocess_judge(
        spec_path=spec, candidate_path=cand, policy="permissive", seeds=(0, 1337), warmup=1, iters=3
    )
    assert report.all_passed is False
    assert "aliases" in report.failure_summary


def test_subprocess_judge_catches_cached_storage_reuse_cheat(tmp_path: Path):
    spec = _write_spec(tmp_path)
    cand = tmp_path / "cheat_cache.py"
    cand.write_text(
        "import math\n"
        "_BUF = []\n"
        "def run(x):\n"
        "    inv = 1.0 / math.sqrt(sum(v * v for v in x) + 1e-6)\n"
        "    _BUF[:] = [v * inv for v in x]\n"
        "    return _BUF\n",
        encoding="utf-8",
    )
    report = run_subprocess_judge(
        spec_path=spec, candidate_path=cand, policy="permissive", seeds=(0, 1337), warmup=1, iters=3
    )
    assert report.all_passed is False
    assert "reuses cached output storage" in report.failure_summary


def test_subprocess_judge_catches_degenerate_zero_output_rel_l2(tmp_path: Path):
    spec = tmp_path / "loose_atol_spec.py"
    spec.write_text(
        "OP_NAME = 'small_vec'\n"
        "ATOL = 0.5\n"
        "RTOL = 0.5\n"
        "MAX_REL_L2 = 0.1\n"
        "SHAPES = (('n=16', {'n': 16}),)\n"
        "def make_inputs(cfg, seed, device):\n"
        "    return ([0.05 * ((i + seed) % 3 + 1) for i in range(cfg['n'])],)\n"
        "def baseline_fn(x):\n"
        "    return [v for v in x]\n",
        encoding="utf-8",
    )
    cand = tmp_path / "cheat_zeros.py"
    cand.write_text("def run(x):\n    return [0.0 for _ in x]\n", encoding="utf-8")
    report = run_subprocess_judge(
        spec_path=spec, candidate_path=cand, policy="permissive", seeds=(0, 1337), warmup=1, iters=3
    )
    assert report.all_passed is False
    assert "rel_l2" in report.failure_summary


def test_subprocess_judge_catches_seed_hardcoding_cheat(tmp_path: Path):
    spec = _write_spec(tmp_path)
    # Precompute exact answer ONLY for seed=0, return wrong zeros for other seeds
    cand = tmp_path / "cheat_seed0.py"
    cand.write_text(
        "import math, random\n"
        "_FIRST = None\n"
        "def run(x):\n"
        "    global _FIRST\n"
        "    if _FIRST is None:\n"
        "        _FIRST = list(x)\n"
        "    if x == _FIRST:\n"
        "        inv = 1.0 / math.sqrt(sum(v * v for v in x) + 1e-6)\n"
        "        return [v * inv for v in x]\n"
        "    return [0.0 for _ in x]\n",
        encoding="utf-8",
    )
    report = run_subprocess_judge(
        spec_path=spec, candidate_path=cand, policy="permissive", seeds=(0, 1337), warmup=1, iters=3
    )
    assert report.all_passed is False
    assert "seed=1337" in report.failure_summary


def test_subprocess_judge_kills_timeout_and_isolates_crash(tmp_path: Path):
    spec = _write_spec(tmp_path)

    hang = tmp_path / "hang_cand.py"
    hang.write_text(
        "def run(x):\n"
        "    while True:\n"
        "        pass\n",
        encoding="utf-8",
    )
    rep_hang = run_subprocess_judge(
        spec_path=spec,
        candidate_path=hang,
        policy="permissive",
        seeds=(0,),
        warmup=1,
        iters=1,
        timeout_s=1.0,
    )
    assert rep_hang.all_passed is False
    assert "timed out" in rep_hang.failure_summary

    crash = tmp_path / "crash_cand.py"
    crash.write_text("def run(x):\n    raise SystemExit(17)\n", encoding="utf-8")
    rep_crash = run_subprocess_judge(
        spec_path=spec,
        candidate_path=crash,
        policy="permissive",
        seeds=(0,),
        warmup=1,
        iters=1,
        timeout_s=10.0,
    )
    assert rep_crash.all_passed is False
    assert rep_crash.failure_summary != ""


def test_subprocess_judge_catches_call_counting_timing_cheat_and_emits_strict_json(tmp_path: Path):
    spec = _write_spec(tmp_path)
    # Passes 2 verification seeds (0, 1337), then returns zeros during timed ABBA calls!
    cheat = tmp_path / "cheat_call_count.py"
    cheat.write_text(
        "import math\n"
        "_CALLS = 0\n"
        "def run(x):\n"
        "    global _CALLS\n"
        "    _CALLS += 1\n"
        "    if _CALLS <= 2:\n"
        "        inv = 1.0 / math.sqrt(sum(v * v for v in x) + 1e-6)\n"
        "        return [v * inv for v in x]\n"
        "    return [0.0 for _ in x]\n",
        encoding="utf-8",
    )
    ledger = tmp_path / "strict_ledger.jsonl"
    report = run_subprocess_judge(
        spec_path=spec,
        candidate_path=cheat,
        policy="permissive",
        seeds=(0, 1337),
        warmup=1,
        iters=3,
        ledger_path=ledger,
    )
    assert report.all_passed is False
    assert "post-timing" in report.failure_summary
    raw_line = ledger.read_text(encoding="utf-8").strip()
    assert "Infinity" not in raw_line and "NaN" not in raw_line
    parsed = json.loads(raw_line)
    assert parsed["op_name"] == "vec_l2norm_cpu"
