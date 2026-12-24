# Copyright 2026 OpenKDA Contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib OpenAI-compatible LLM proposer and offline proposers for OpenKDA."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

from ..backends.base import DeviceInfo, LanguageProfile
from ..judge.static_gate import StaticPolicy

_FENCED_PY_RE = re.compile(r"```(?:python3?|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class ProposalContext:
    """Structured prompt context delivered to a kernel proposer at generation ``g``."""

    generation: int
    op_name: str
    device: DeviceInfo
    language: LanguageProfile
    parent_code: str
    parent_speedup: float
    best_speedup: float
    policy: StaticPolicy = "pure_triton"
    entrypoint: str = "run"
    skill_block: str = ""
    profiler_feedback: str = ""
    recent_history: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class CandidateProposal:
    """One proposed kernel source produced by an LLM or deterministic proposer."""

    code: str
    rationale: str = ""
    model: str = "unknown"


class CandidateProposer(Protocol):
    """Pluggable kernel-proposal interface for OpenKDA evolutionary search."""

    def propose(self, ctx: ProposalContext) -> CandidateProposal:
        ...


def extract_python_code(text: str) -> str:
    """Extract the largest fenced Python code block from an LLM reply."""
    matches = _FENCED_PY_RE.findall(text)
    if matches:
        # Pick the longest block containing 'def ' if multiple blocks appear
        with_defs = [m.strip() for m in matches if "def " in m]
        if with_defs:
            return max(with_defs, key=len)
        return max((m.strip() for m in matches), key=len)
    return text.strip()


def build_agent_messages(ctx: ProposalContext) -> list[dict[str, str]]:
    """Build deterministic system + user messages incorporating hardware skills & judge history."""
    system_prompt = (
        "You are OpenKDA, an expert multi-backend GPU/NPU kernel optimization agent.\n"
        f"Target Hardware: {ctx.device.name} (vendor={ctx.device.vendor}, arch={ctx.device.arch}, "
        f"CUs={ctx.device.compute_units}, wave_size={ctx.device.wave_size}, "
        f"SRAM/LDS={ctx.device.shared_memory_bytes}B, L2={ctx.device.l2_cache_bytes // (1024 * 1024)}MB, "
        f"unified_memory={ctx.device.unified_memory}).\n"
        f"DSL Profile: {ctx.language.title} ({ctx.language.compiler}).\n"
        f"Authoring Scope: {ctx.language.authoring_scope}\n"
        f"Language Rule: {ctx.language.language_rule}\n"
        f"Anti-Cheat Policy: {ctx.policy}. You MUST return a complete standalone Python module "
        f"defining top-level `def {ctx.entrypoint}(*args)`. Do NOT mutate read-only inputs, "
        "do NOT alias inputs or cache outputs across calls, and do NOT call forbidden library shortcuts.\n"
        "Respond with a brief one-line rationale followed by a single ```python ... ``` code block."
    )
    if ctx.skill_block:
        system_prompt += "\n\n" + ctx.skill_block

    history_str = (
        "\n".join(f"- {item}" for item in ctx.recent_history)
        if ctx.recent_history
        else "- (no prior iterations yet)"
    )
    prof_section = (
        f"\nHardware Profiler Feedback:\n{ctx.profiler_feedback}\n"
        if ctx.profiler_feedback
        else ""
    )
    user_prompt = (
        f"Operator: {ctx.op_name} | Generation: {ctx.generation}\n"
        f"Current Parent Speedup vs Baseline: {ctx.parent_speedup:.3f}x "
        f"(Best so far: {ctx.best_speedup:.3f}x)\n\n"
        f"Recent Judge Feedback:\n{history_str}\n"
        f"{prof_section}\n"
        f"Current Parent Kernel:\n```python\n{ctx.parent_code}\n```\n\n"
        "Propose an improved kernel fixing any prior failure or reducing memory/compute latency."
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


class OpenAICompatibleProposer:
    """Zero-dependency OpenAI-compatible HTTP chat-completions proposer.

    Works with ModelScope Inference API, vLLM, SGLang, OpenAI, DeepSeek, or local
    loopback test servers via ``base_url`` / ``OPENKDA_API_BASE``.
    """

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 4096,
        timeout_s: float = 120.0,
    ) -> None:
        self.base_url = (
            base_url
            or os.environ.get("OPENKDA_API_BASE")
            or "https://api-inference.modelscope.cn/v1"
        ).rstrip("/")
        self.api_key = (
            api_key
            if api_key is not None
            else os.environ.get("OPENKDA_API_KEY", "")
        )
        self.model = (
            model
            or os.environ.get("OPENKDA_MODEL")
            or "Qwen/Qwen3-Coder-480B-A35B-Instruct"
        )
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s

    def propose(self, ctx: ProposalContext) -> CandidateProposal:
        endpoint = (
            self.base_url
            if self.base_url.endswith("/chat/completions")
            else f"{self.base_url}/chat/completions"
        )
        body = json.dumps(
            {
                "model": self.model,
                "messages": build_agent_messages(ctx),
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
            }
        ).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        req = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                raw = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            raise RuntimeError(
                f"LLM endpoint HTTP {exc.code} from {endpoint}: {detail}"
            ) from exc

        parsed = json.loads(raw)
        choices = parsed.get("choices") or []
        if not choices:
            raise RuntimeError(f"LLM endpoint returned empty choices: {raw[:200]}")
        raw_content = choices[0].get("message", {}).get("content")
        content = raw_content if isinstance(raw_content, str) else ""
        if not content.strip():
            raise RuntimeError(f"LLM endpoint returned empty message content: {raw[:200]}")
        code = extract_python_code(content)
        first_line = next(
            (ln.strip() for ln in content.splitlines() if ln.strip() and not ln.strip().startswith("```")),
            "LLM kernel proposal",
        )
        return CandidateProposal(
            code=code,
            rationale=first_line[:240],
            model=str(parsed.get("model", self.model)),
        )


class ScriptedProposer:
    """Deterministic sequence proposer for offline CI, unit tests, and demos."""

    def __init__(
        self,
        proposals: Sequence[tuple[str, str]],
        *,
        model_name: str = "scripted-offline",
    ) -> None:
        self._proposals = list(proposals)
        self._model_name = model_name
        self._cursor = 0
        self.seen_contexts: list[ProposalContext] = []

    def propose(self, ctx: ProposalContext) -> CandidateProposal:
        self.seen_contexts.append(ctx)
        if not self._proposals:
            return CandidateProposal(
                code=ctx.parent_code,
                rationale="identity fallback",
                model=self._model_name,
            )
        idx = min(self._cursor, len(self._proposals) - 1)
        self._cursor += 1
        rationale, code = self._proposals[idx]
        return CandidateProposal(code=code, rationale=rationale, model=self._model_name)
