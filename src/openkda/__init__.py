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
    "LanguageProfile",
    "MetaXMACABackend",
    "NVIDIACUDABackend",
    "OpenAICompatibleProposer",
    "ProposalContext",
    "ScriptedProposer",
    "ShapeResult",
    "StaticGateResult",
    "build_skill_prompt_block",
    "check_source",
    "detect_backend",
    "list_backends",
    "run_abba_judge",
    "run_subprocess_judge",
    "skill_names_for_device",
]
