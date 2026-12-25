# Copyright 2026 OpenKDA Contributors
# SPDX-License-Identifier: Apache-2.0

"""Autonomous evolutionary kernel optimization loop for OpenKDA."""

from __future__ import annotations

import dataclasses
import fcntl
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from ..backends.base import DeviceInfo, LanguageProfile
from ..judge.isolated_judge import JudgeReport
from ..judge.static_gate import StaticPolicy
from ..judge.subprocess_judge import run_subprocess_judge
from ..profilers.rocprof import format_judge_shape_feedback
from ..skills import build_skill_prompt_block
from .llm_client import CandidateProposer, ProposalContext


@dataclass(frozen=True)
class GenerationRecord:
    """Summary of one evaluated generation inside the evolutionary loop."""

    generation: int
    candidate_file: str
    candidate_sha256: str
    rationale: str
    model: str
    static_gate_passed: bool
    all_passed: bool
    geomean_vs_baseline: float
    promoted: bool
    failure_summary: str = ""


@dataclass(frozen=True)
class EvolutionSummary:
    """Final outcome of an autonomous OpenKDA kernel evolution run."""

    op_name: str
    vendor: str
    device_name: str
    device_arch: str
    seed_speedup: float
    best_speedup: float
    best_candidate_path: str
    best_candidate_sha256: str
    total_generations: int
    valid_candidates: int
    static_rejections: int
    runtime_failures: int
    records: tuple[GenerationRecord, ...] = ()


def _append_trajectory(path: Path, record: GenerationRecord) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_suffix(path.suffix + ".lock")
    line = json.dumps(dataclasses.asdict(record), ensure_ascii=False) + "\n"
    with lock_path.open("a+", encoding="utf-8") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        try:
            with path.open("a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()
        finally:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)


def _format_history_line(rec: GenerationRecord) -> str:
    if rec.all_passed:
        tag = "PROMOTED" if rec.promoted else "PASS"
        return (
            f"gen={rec.generation} [{tag}] speedup={rec.geomean_vs_baseline:.3f}x "
            f"({rec.rationale})"
        )
    stage = "STATIC_REJECT" if not rec.static_gate_passed else "JUDGE_FAIL"
    return (
        f"gen={rec.generation} [{stage}] {rec.failure_summary[:220]} "
        f"({rec.rationale})"
    )


class EvolutionaryKernelAgent:
    """Hardware-aware autonomous Kernel Design Agent with subprocess anti-cheat gating.

    Lifecycle per generation:
      1. Assemble prompt with ``DeviceInfo``, ``LanguageProfile``, auto-injected
         ``skills/*/SKILL.md``, optional profiler summary, and recent judge diagnostics.
      2. Request next candidate kernel from ``proposer`` (OpenAI-compatible LLM or scripted).
      3. Persist candidate file for auditability and run Stage 0 AST static gate +
         isolated child-subprocess multi-seed ABBA judge.
      4. Promote strictly verified faster kernels to ``out_dir/best_kernel.py`` and log
         every attempt (including rejected cheats and timeouts) to tamper-evident JSONL.
    """

    def __init__(
        self,
        *,
        proposer: CandidateProposer,
        device: DeviceInfo,
        language: LanguageProfile,
        device_type: str = "cpu",
        visible_device_env: tuple[str, str] | None = None,
        l2_flush_bytes: int = 0,
        policy: StaticPolicy = "pure_triton",
        entrypoint: str = "run",
        seeds: Sequence[int] = (0, 1337, 2027),
        warmup: int = 5,
        iters: int = 15,
        timeout_s: float = 120.0,
        extra_skills: Sequence[str] = (),
        skills_root: Path | None = None,
        profiler_feedback: str = "",
        extra_pythonpath: Sequence[Path] = (),
    ) -> None:
        self.proposer = proposer
        self.device = device
        self.language = language
        self.device_type = device_type
        self.visible_device_env = visible_device_env
        self.l2_flush_bytes = l2_flush_bytes
        self.policy = policy
        self.entrypoint = entrypoint
        self.seeds = tuple(seeds)
        self.warmup = warmup
        self.iters = iters
        self.timeout_s = timeout_s
        self.profiler_feedback = profiler_feedback
        self.extra_pythonpath = tuple(extra_pythonpath)
        self.skill_block = build_skill_prompt_block(
            device, extra_skills=extra_skills, skills_root=skills_root
        )

    def _judge(
        self, spec_path: Path, candidate_path: Path, ledger_path: Path
    ) -> JudgeReport:
        return run_subprocess_judge(
            spec_path=spec_path,
            candidate_path=candidate_path,
            entrypoint=self.entrypoint,
            policy=self.policy,
            vendor=self.device.vendor,
            device_name=self.device.name,
            device_arch=self.device.arch,
            device_type=self.device_type,
            visible_device_env=self.visible_device_env,
            seeds=self.seeds,
            l2_flush_bytes=self.l2_flush_bytes,
            warmup=self.warmup,
            iters=self.iters,
            timeout_s=self.timeout_s,
            ledger_path=ledger_path,
            extra_pythonpath=self.extra_pythonpath,
        )

    def run(
        self,
        *,
        spec_path: Path,
        seed_kernel_path: Path,
        out_dir: Path,
        max_generations: int = 5,
        target_speedup: float | None = None,
        patience: int | None = None,
        min_improvement: float = 0.01,
        ledger_path: Path | None = None,
    ) -> EvolutionSummary:
        out_dir.mkdir(parents=True, exist_ok=True)
        judge_ledger = ledger_path if ledger_path is not None else out_dir / "judge_ledger.jsonl"
        traj_path = out_dir / "trajectory.jsonl"
        best_path = out_dir / "best_kernel.py"

        seed_code = seed_kernel_path.read_text(encoding="utf-8")
        gen0_path = out_dir / "gen_000_seed.py"
        gen0_path.write_text(seed_code, encoding="utf-8")

        records: list[GenerationRecord] = []
        history_lines: list[str] = []
        valid_count = 0
        static_rejects = 0
        runtime_fails = 0

        # Evaluate Gen 0 seed kernel through the exact same isolated judge
        seed_report = self._judge(spec_path, gen0_path, judge_ledger)
        op_name = seed_report.op_name
        best_code = seed_code
        best_speedup = seed_report.geomean_vs_baseline if seed_report.all_passed else 0.0
        best_sha = seed_report.candidate_sha256 if seed_report.all_passed else ""
        seed_speedup = best_speedup
        latest_shape_feedback = format_judge_shape_feedback(seed_report)

        if seed_report.all_passed:
            valid_count += 1
            best_path.write_text(seed_code, encoding="utf-8")
        elif not seed_report.static_gate_passed:
            static_rejects += 1
        else:
            runtime_fails += 1

        rec0 = GenerationRecord(
            generation=0,
            candidate_file=gen0_path.name,
            candidate_sha256=seed_report.candidate_sha256,
            rationale="seed kernel",
            model="seed",
            static_gate_passed=seed_report.static_gate_passed,
            all_passed=seed_report.all_passed,
            geomean_vs_baseline=seed_report.geomean_vs_baseline,
            promoted=seed_report.all_passed,
            failure_summary=seed_report.failure_summary,
        )
        records.append(rec0)
        history_lines.append(_format_history_line(rec0))
        _append_trajectory(traj_path, rec0)

        no_improve_streak = 0
        for gen in range(1, max_generations + 1):
            if target_speedup is not None and best_speedup >= target_speedup:
                break
            if patience is not None and no_improve_streak >= patience:
                break

            combined_feedback_parts = [
                part for part in (self.profiler_feedback.strip(), latest_shape_feedback.strip()) if part
            ]
            ctx = ProposalContext(
                generation=gen,
                op_name=op_name,
                device=self.device,
                language=self.language,
                parent_code=best_code,
                parent_speedup=best_speedup,
                best_speedup=best_speedup,
                policy=self.policy,
                entrypoint=self.entrypoint,
                skill_block=self.skill_block,
                profiler_feedback="\n\n".join(combined_feedback_parts),
                recent_history=tuple(history_lines[-6:]),
            )
            try:
                proposal = self.proposer.propose(ctx)
            except Exception as exc:
                no_improve_streak += 1
                runtime_fails += 1
                rec = GenerationRecord(
                    generation=gen,
                    candidate_file="",
                    candidate_sha256="",
                    rationale="proposer error",
                    model="error",
                    static_gate_passed=False,
                    all_passed=False,
                    geomean_vs_baseline=0.0,
                    promoted=False,
                    failure_summary=f"proposer failed: {type(exc).__name__}: {exc}",
                )
                records.append(rec)
                history_lines.append(_format_history_line(rec))
                _append_trajectory(traj_path, rec)
                continue
            cand_path = out_dir / f"gen_{gen:03d}_candidate.py"
            cand_path.write_text(proposal.code, encoding="utf-8")

            report = self._judge(spec_path, cand_path, judge_ledger)
            if report.results:
                latest_shape_feedback = format_judge_shape_feedback(report)
            promoted = False
            if report.all_passed:
                valid_count += 1
                threshold = best_speedup * (1.0 + min_improvement) if best_speedup > 0.0 else 0.0
                if best_sha == "" or report.geomean_vs_baseline > threshold:
                    best_code = proposal.code
                    best_speedup = report.geomean_vs_baseline
                    best_sha = report.candidate_sha256
                    best_path.write_text(proposal.code, encoding="utf-8")
                    promoted = True
                    no_improve_streak = 0
                else:
                    no_improve_streak += 1
            else:
                no_improve_streak += 1
                if not report.static_gate_passed:
                    static_rejects += 1
                else:
                    runtime_fails += 1

            rec = GenerationRecord(
                generation=gen,
                candidate_file=cand_path.name,
                candidate_sha256=report.candidate_sha256,
                rationale=proposal.rationale,
                model=proposal.model,
                static_gate_passed=report.static_gate_passed,
                all_passed=report.all_passed,
                geomean_vs_baseline=report.geomean_vs_baseline,
                promoted=promoted,
                failure_summary=report.failure_summary,
            )
            records.append(rec)
            history_lines.append(_format_history_line(rec))
            _append_trajectory(traj_path, rec)

        return EvolutionSummary(
            op_name=op_name,
            vendor=self.device.vendor,
            device_name=self.device.name,
            device_arch=self.device.arch,
            seed_speedup=seed_speedup,
            best_speedup=best_speedup,
            best_candidate_path=str(best_path) if best_sha else "",
            best_candidate_sha256=best_sha,
            total_generations=len(records) - 1,
            valid_candidates=valid_count,
            static_rejections=static_rejects,
            runtime_failures=runtime_fails,
            records=tuple(records),
        )
