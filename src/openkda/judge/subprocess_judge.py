# Copyright 2026 OpenKDA Contributors
# SPDX-License-Identifier: Apache-2.0

"""Parent-side subprocess isolated judge orchestrator for OpenKDA."""

from __future__ import annotations

import ast
import contextlib
import json
import os
import secrets
import signal
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

from .isolated_judge import JudgeReport, ShapeResult, sha256_file
from .static_gate import StaticPolicy, check_source

_SENSITIVE_ENV_SUBSTRINGS = (
    "API_KEY",
    "SECRET",
    "TOKEN",
    "PASSWORD",
    "PASSWD",
    "CREDENTIAL",
    "PRIVATE_KEY",
    "COOKIE",
    "AUTH",
)


def _extract_spec_op_name(spec_path: Path) -> str:
    """Read literal OP_NAME from spec file via AST without executing it."""
    try:
        tree = ast.parse(spec_path.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if (
                        isinstance(target, ast.Name)
                        and target.id == "OP_NAME"
                        and isinstance(node.value, ast.Constant)
                        and isinstance(node.value.value, str)
                    ):
                        return node.value.value
    except (OSError, SyntaxError):
        pass
    return spec_path.stem


def build_sanitized_env(
    *,
    sandbox_dir: Path,
    extra_pythonpath: Sequence[Path] = (),
    extra_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build a child-worker environment stripped of host secrets and redirected to sandbox_dir."""
    clean: dict[str, str] = {}
    for key, val in os.environ.items():
        upper = key.upper()
        if any(tok in upper for tok in _SENSITIVE_ENV_SUBSTRINGS):
            continue
        clean[key] = val

    # Preserve Triton compile cache across isolated generations so autotune stays fast
    if "TRITON_CACHE_DIR" not in clean:
        orig_home = os.environ.get("HOME")
        if orig_home:
            clean["TRITON_CACHE_DIR"] = str(Path(orig_home) / ".triton" / "cache")

    pkg_src = Path(__file__).resolve().parents[2]
    py_entries = [str(pkg_src)] + [str(p.resolve()) for p in extra_pythonpath]
    existing_pp = clean.get("PYTHONPATH", "")
    if existing_pp:
        py_entries.append(existing_pp)
    clean["PYTHONPATH"] = os.pathsep.join(py_entries)
    clean["HOME"] = str(sandbox_dir)
    clean["TMPDIR"] = str(sandbox_dir)
    clean["PYTHONDONTWRITEBYTECODE"] = "1"
    if extra_env:
        clean.update(extra_env)
    return clean


def _report_from_dict(data: dict) -> JudgeReport:
    shapes = tuple(ShapeResult(**item) for item in data.get("results", ()))
    return JudgeReport(
        op_name=str(data["op_name"]),
        vendor=str(data["vendor"]),
        device_name=str(data["device_name"]),
        device_arch=str(data["device_arch"]),
        candidate_path=str(data["candidate_path"]),
        candidate_sha256=str(data["candidate_sha256"]),
        l2_flush_bytes=int(data["l2_flush_bytes"]),
        warmup_iters=int(data["warmup_iters"]),
        bench_iters=int(data["bench_iters"]),
        all_passed=bool(data["all_passed"]),
        geomean_vs_baseline=float(data["geomean_vs_baseline"]),
        geomean_vs_reference=(
            float(data["geomean_vs_reference"])
            if data.get("geomean_vs_reference") is not None
            else None
        ),
        results=shapes,
        isolation_mode=str(data.get("isolation_mode", "subprocess")),
        seeds_verified=tuple(int(s) for s in data.get("seeds_verified", (0,))),
        static_gate_passed=bool(data.get("static_gate_passed", True)),
        static_violations=tuple(str(v) for v in data.get("static_violations", ())),
        failure_summary=str(data.get("failure_summary", "")),
    )


def run_subprocess_judge(
    *,
    spec_path: Path,
    candidate_path: Path,
    entrypoint: str = "run",
    policy: StaticPolicy = "pure_triton",
    vendor: str = "cpu",
    device_name: str = "CPU",
    device_arch: str = "host",
    device_type: str = "cpu",
    visible_device_env: tuple[str, str] | None = None,
    seeds: Sequence[int] = (0, 1337, 2027),
    l2_flush_bytes: int = 0,
    warmup: int = 5,
    iters: int = 15,
    timeout_s: float = 120.0,
    ledger_path: Path | None = None,
    extra_pythonpath: Sequence[Path] = (),
    python_executable: str | None = None,
) -> JudgeReport:
    """Evaluate a candidate kernel in an isolated child process with Stage 0 AST gating."""
    spec_resolved = spec_path.resolve()
    cand_resolved = candidate_path.resolve()
    op_name_hint = _extract_spec_op_name(spec_resolved)
    source = cand_resolved.read_text(encoding="utf-8")
    digest = sha256_file(cand_resolved)
    seed_tuple = tuple(int(s) for s in seeds) if seeds else (0,)

    # Stage 0: AST static anti-cheat gate BEFORE launching any worker
    gate = check_source(source, policy=policy, entrypoint=entrypoint)
    if not gate.passed:
        violations = tuple(v.format_short() for v in gate.violations)
        report = JudgeReport(
            op_name=op_name_hint,
            vendor=vendor,
            device_name=device_name,
            device_arch=device_arch,
            candidate_path=str(cand_resolved),
            candidate_sha256=digest,
            l2_flush_bytes=l2_flush_bytes,
            warmup_iters=warmup,
            bench_iters=iters,
            all_passed=False,
            geomean_vs_baseline=0.0,
            geomean_vs_reference=None,
            results=(),
            isolation_mode="subprocess",
            seeds_verified=seed_tuple,
            static_gate_passed=False,
            static_violations=violations,
            failure_summary=f"Stage 0 static gate rejected candidate: {gate.summary()}",
        )
        if ledger_path is not None:
            report.append_jsonl(ledger_path)
        return report

    nonce = secrets.token_hex(16)
    with tempfile.TemporaryDirectory(prefix="openkda_worker_") as tmp:
        sandbox_dir = Path(tmp)
        result_file = sandbox_dir / f"result_{secrets.token_hex(8)}.json"
        worker_env_overrides: dict[str, str] = {"OPENKDA_WORKER_NONCE": nonce}
        if visible_device_env is not None:
            env_var, env_val = visible_device_env
            worker_env_overrides[env_var] = env_val
        env = build_sanitized_env(
            sandbox_dir=sandbox_dir,
            extra_pythonpath=(spec_resolved.parent, *extra_pythonpath),
            extra_env=worker_env_overrides,
        )
        cmd = [
            python_executable or sys.executable,
            "-m",
            "openkda.judge._worker",
            "--spec",
            str(spec_resolved),
            "--candidate",
            str(cand_resolved),
            "--result-file",
            str(result_file),
            "--entrypoint",
            entrypoint,
            "--vendor",
            vendor,
            "--device-name",
            device_name,
            "--device-arch",
            device_arch,
            "--device-type",
            device_type,
            "--seeds",
            ",".join(str(s) for s in seed_tuple),
            "--l2-flush-bytes",
            str(l2_flush_bytes),
            "--warmup",
            str(warmup),
            "--iters",
            str(iters),
        ]

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
            cwd=str(sandbox_dir),
            start_new_session=True,
        )
        try:
            _stdout, stderr = proc.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(OSError):
                os.killpg(proc.pid, signal.SIGKILL)
            with contextlib.suppress(OSError):
                proc.kill()
            try:
                proc.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                if proc.stdout:
                    proc.stdout.close()
                if proc.stderr:
                    proc.stderr.close()
            report = JudgeReport(
                op_name=op_name_hint,
                vendor=vendor,
                device_name=device_name,
                device_arch=device_arch,
                candidate_path=str(cand_resolved),
                candidate_sha256=digest,
                l2_flush_bytes=l2_flush_bytes,
                warmup_iters=warmup,
                bench_iters=iters,
                all_passed=False,
                geomean_vs_baseline=0.0,
                geomean_vs_reference=None,
                results=(),
                isolation_mode="subprocess",
                seeds_verified=seed_tuple,
                static_gate_passed=True,
                failure_summary=f"worker timed out after {timeout_s:.1f}s (process group SIGKILLed)",
            )
            if ledger_path is not None:
                report.append_jsonl(ledger_path)
            return report

        err_msg = ""
        if result_file.is_file():
            try:
                payload = json.loads(result_file.read_text(encoding="utf-8"))
            except (ValueError, OSError) as exc:
                err_msg = f"corrupt worker result JSON: {exc}"
            else:
                if payload.get("nonce") != nonce:
                    err_msg = "anti-cheat violation: worker result nonce mismatch (possible forgery)"
                elif proc.returncode == 0 and payload.get("status") == "ok" and "report" in payload:
                    report = _report_from_dict(payload["report"])
                    if report.candidate_sha256 != digest:
                        err_msg = "anti-cheat violation: worker reported candidate SHA-256 mismatch"
                    elif not report.results:
                        err_msg = "anti-cheat violation: worker returned empty shape results"
                    else:
                        if ledger_path is not None:
                            report.append_jsonl(ledger_path)
                        return report
                else:
                    err_msg = (
                        f"{payload.get('error_type', 'WorkerError')}: {payload.get('error', '')}"
                        if payload.get("error")
                        else f"worker exited with code {proc.returncode}"
                    )
        else:
            tail = (stderr or "").strip().splitlines()[-3:]
            err_msg = (
                f"worker exited with code {proc.returncode} without result"
                + (f": {' | '.join(tail)}" if tail else "")
            )

        report = JudgeReport(
            op_name=op_name_hint,
            vendor=vendor,
            device_name=device_name,
            device_arch=device_arch,
            candidate_path=str(cand_resolved),
            candidate_sha256=digest,
            l2_flush_bytes=l2_flush_bytes,
            warmup_iters=warmup,
            bench_iters=iters,
            all_passed=False,
            geomean_vs_baseline=0.0,
            geomean_vs_reference=None,
            results=(),
            isolation_mode="subprocess",
            seeds_verified=seed_tuple,
            static_gate_passed=True,
            failure_summary=err_msg,
        )
        if ledger_path is not None:
            report.append_jsonl(ledger_path)
        return report
