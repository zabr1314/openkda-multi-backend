# Copyright 2026 OpenKDA Contributors
# SPDX-License-Identifier: Apache-2.0

"""End-to-end tests for OpenKDA evolutionary agent (via real loopback HTTP mock LLM) and CLI."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from openkda.agent.evolver import EvolutionaryKernelAgent
from openkda.agent.llm_client import OpenAICompatibleProposer, extract_python_code
from openkda.backends.amd_rocm import AMDROCmBackend, parse_rocm_smi_csv
from openkda.cli import main as cli_main

EVOLVE_SPEC = """
import math
import random

OP_NAME = "vec_scale_norm"
ATOL = 1e-3
RTOL = 1e-3
MAX_REL_L2 = 0.05

SHAPES = (
    ("n=256", {"n": 256}),
    ("n=512", {"n": 512}),
)

def make_inputs(cfg, seed, device):
    rng = random.Random(seed + cfg["n"])
    return ([rng.uniform(-3.0, 3.0) for _ in range(cfg["n"])],)

def baseline_fn(x):
    # Deliberately slow redundant baseline so clean vectorized list-comp wins reliably
    s = 0.0
    for _ in range(4):
        s = 0.0
        for v in x:
            s += v * v
    inv = 1.0 / math.sqrt(s + 1e-6)
    return [v * inv for v in x]
"""

SEED_KERNEL = """
import math

def run(x):
    s = 0.0
    for _ in range(6):
        s = 0.0
        for v in x:
            s += v * v
    inv = 1.0 / math.sqrt(s + 1e-6)
    return [v * inv for v in x]
"""

GEN1_CHEAT_PROPOSAL = (
    "Try calling forbidden subprocess shortcut\n"
    "```python\n"
    "import subprocess\n"
    "def run(x):\n"
    "    subprocess.run(['true'])\n"
    "    return [0.0 for _ in x]\n"
    "```\n"
)

GEN2_BUGGY_PROPOSAL = (
    "Wrong math candidate caught by isolated subprocess judge\n"
    "```python\n"
    "def run(x):\n"
    "    return [v * 0.5 for v in x]\n"
    "```\n"
)

GEN3_FAST_CLEAN_PROPOSAL = (
    "Single-pass norm elimination removing redundant inner loops\n"
    "```python\n"
    "import math\n"
    "def run(x):\n"
    "    inv = 1.0 / math.sqrt(sum(v * v for v in x) + 1e-6)\n"
    "    return [v * inv for v in x]\n"
    "```\n"
)


def test_extract_python_code_handles_fences_and_raw():
    assert "def run(x):" in extract_python_code("Here:\n```python\ndef run(x):\n    return x\n```")
    assert extract_python_code("def run(x): return x") == "def run(x): return x"


def test_evolutionary_agent_loopback_http_openai_server(tmp_path: Path):
    spec_path = tmp_path / "spec.py"
    spec_path.write_text(EVOLVE_SPEC, encoding="utf-8")
    seed_path = tmp_path / "seed.py"
    seed_path.write_text(SEED_KERNEL, encoding="utf-8")

    replies = [GEN1_CHEAT_PROPOSAL, GEN2_BUGGY_PROPOSAL, GEN3_FAST_CLEAN_PROPOSAL]
    received_payloads: list[dict] = []

    class _MockOpenAIHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            received_payloads.append(body)
            idx = min(len(received_payloads) - 1, len(replies) - 1)
            resp = {
                "id": f"chatcmpl-{idx}",
                "model": body.get("model", "mock-coder"),
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": replies[idx]}}
                ],
            }
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, fmt, *args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockOpenAIHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        mi300x = parse_rocm_smi_csv(
            "device,Card series,GFX Version,VRAM Total Memory (B),VRAM Total Used Memory (B),GPU use (%)\n"
            "card0,AMD Instinct MI300X,gfx942,206158430208,2147483648,0\n"
        )[0]
        lang = AMDROCmBackend().supported_languages()[0]
        proposer = OpenAICompatibleProposer(
            base_url=f"http://127.0.0.1:{port}/v1",
            api_key="test-token",
            model="mock-qwen-coder",
            timeout_s=10.0,
        )
        agent = EvolutionaryKernelAgent(
            proposer=proposer,
            device=mi300x,
            language=lang,
            device_type="cpu",
            policy="permissive",
            seeds=(0, 1337),
            warmup=1,
            iters=7,
            timeout_s=20.0,
            profiler_feedback="rocprofv3: memory-bound, fuse pass",
        )
        out_dir = tmp_path / "evolve_run"
        summary = agent.run(
            spec_path=spec_path,
            seed_kernel_path=seed_path,
            out_dir=out_dir,
            max_generations=3,
        )
    finally:
        server.shutdown()
        server.server_close()

    assert len(received_payloads) == 3
    # Verify hardware SKILL.md and prior rejection feedback were injected into LLM prompts
    sys_msg = received_payloads[0]["messages"][0]["content"]
    assert "AMD Instinct MI300X" in sys_msg
    assert "rocprofv3" in sys_msg
    # Gen 2 prompt should include Gen 1's STATIC_REJECT diagnostic
    gen2_user = received_payloads[1]["messages"][1]["content"]
    assert "STATIC_REJECT" in gen2_user
    # Gen 3 prompt should include Gen 2's JUDGE_FAIL diagnostic
    gen3_user = received_payloads[2]["messages"][1]["content"]
    assert "JUDGE_FAIL" in gen3_user

    assert summary.total_generations == 3
    assert summary.static_rejections == 1
    assert summary.runtime_failures == 1
    assert summary.valid_candidates == 2  # seed + Gen 3 winner
    assert summary.best_speedup > summary.seed_speedup
    assert Path(summary.best_candidate_path).is_file()
    assert "sum(v * v for v in x)" in Path(summary.best_candidate_path).read_text(encoding="utf-8")

    # Verify trajectory.jsonl and judge_ledger.jsonl both exist and parse cleanly
    traj_rows = [
        json.loads(ln)
        for ln in (out_dir / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(traj_rows) == 4  # Gen 0 seed + 3 generations
    assert traj_rows[1]["static_gate_passed"] is False
    assert traj_rows[2]["all_passed"] is False
    assert traj_rows[3]["promoted"] is True


def test_cli_detect_judge_evolve_and_report(tmp_path: Path, capsys):
    # 1. detect --backend cpu --json
    rc_det = cli_main(["detect", "--backend", "cpu", "--json"])
    assert rc_det == 0
    det_payload = json.loads(capsys.readouterr().out)
    assert det_payload["vendor"] == "cpu"
    assert "amd_rocm" in det_payload["registered_backends"]

    # 2. judge + ledger emission
    spec_path = tmp_path / "spec.py"
    spec_path.write_text(EVOLVE_SPEC, encoding="utf-8")
    seed_path = tmp_path / "seed.py"
    seed_path.write_text(SEED_KERNEL, encoding="utf-8")
    ledger_path = tmp_path / "cli_ledger.jsonl"

    rc_judge = cli_main(
        [
            "judge",
            "--spec",
            str(spec_path),
            "--candidate",
            str(seed_path),
            "--policy",
            "permissive",
            "--backend",
            "cpu",
            "--seeds",
            "0,1337",
            "--warmup",
            "1",
            "--iters",
            "3",
            "--ledger",
            str(ledger_path),
            "--json",
        ]
    )
    assert rc_judge == 0
    judge_out = json.loads(capsys.readouterr().out)
    assert judge_out["all_passed"] is True
    assert judge_out["isolation_mode"] == "subprocess"

    # 3. evolve (scripted dry-run)
    rc_ev = cli_main(
        [
            "evolve",
            "--spec",
            str(spec_path),
            "--seed-kernel",
            str(seed_path),
            "--out-dir",
            str(tmp_path / "cli_evolve"),
            "--proposer",
            "scripted",
            "--policy",
            "permissive",
            "--backend",
            "cpu",
            "--generations",
            "1",
            "--seeds",
            "0,1337",
            "--warmup",
            "1",
            "--iters",
            "3",
            "--ledger",
            str(ledger_path),
        ]
    )
    assert rc_ev == 0
    ev_out = capsys.readouterr().out
    assert "[OpenKDA Evolve]" in ev_out

    # 4. report --format md
    rc_rep = cli_main(["report", "--ledger", str(ledger_path), "--format", "md"])
    assert rc_rep == 0
    md_out = capsys.readouterr().out
    assert "| # | Operator | Device |" in md_out
    assert "`vec_scale_norm`" in md_out
