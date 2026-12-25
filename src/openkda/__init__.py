# Copyright 2026 OpenKDA Contributors
# SPDX-License-Identifier: Apache-2.0

"""OpenKDA: Open Multi-Backend Kernel Design Agent."""

from .agent import (
    CandidateProposal,
    CandidateProposer,
    EvolutionaryKernelAgent,
    EvolutionSummary,
    OpenAICompatibleProposer,
    ProposalContext,
    ScriptedProposer,
)
from .backends.amd_rocm import AMDROCmBackend
from .backends.ascend_npu import AscendNPUBackend
from .backends.base import DeviceInfo, HardwareBackend, LanguageProfile
from .backends.metax_maca import MetaXMACABackend
from .backends.nvidia_cuda import NVIDIACUDABackend
from .backends.registry import detect_backend, list_backends
from .judge import (
    JudgeReport,
    ShapeResult,
    StaticGateResult,
    check_source,
    run_abba_judge,
    run_subprocess_judge,
)
from .profilers import (
    KernelProfileEntry,
    RocprofReport,
    classify_amd_bottleneck,
    format_profiler_feedback,
    parse_rocprof_directory,
)
from .reporting import format_ledger_html, format_ledger_markdown
from .skills import build_skill_prompt_block, skill_names_for_device

__all__ = [
    "AMDROCmBackend",
    "AscendNPUBackend",
    "CandidateProposal",
    "CandidateProposer",
    "DeviceInfo",
    "EvolutionSummary",
    "EvolutionaryKernelAgent",
    "HardwareBackend",
    "JudgeReport",
    "KernelProfileEntry",
    "LanguageProfile",
    "MetaXMACABackend",
    "NVIDIACUDABackend",
    "OpenAICompatibleProposer",
    "ProposalContext",
    "RocprofReport",
    "ScriptedProposer",
    "ShapeResult",
    "StaticGateResult",
    "build_skill_prompt_block",
    "check_source",
    "classify_amd_bottleneck",
    "detect_backend",
    "format_ledger_html",
    "format_ledger_markdown",
    "format_profiler_feedback",
    "list_backends",
    "parse_rocprof_directory",
    "run_abba_judge",
    "run_subprocess_judge",
    "skill_names_for_device",
]
