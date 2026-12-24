# Copyright 2026 OpenKDA Contributors
# SPDX-License-Identifier: Apache-2.0

"""Hardware-aware SKILL.md discovery and prompt injection for OpenKDA agents."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from .backends.base import DeviceInfo

_DEFAULT_SKILL_MAP: dict[tuple[str, str], tuple[str, ...]] = {
    ("amd_rocm", "gfx1151"): ("amd-strix-halo-gfx1151", "rocm-profiling"),
    ("amd_rocm", "gfx1201"): ("amd-r9700-gfx1201", "rocm-profiling"),
    ("amd_rocm", "gfx942"): ("amd-mi300x-gfx942", "rocm-profiling"),
    ("metax_maca", "maca_80"): ("metax-c550-maca",),
}


def default_skills_root() -> Path:
    """Locate bundled ``skills/`` directory across editable and wheel installs."""
    pkg_bundled = Path(__file__).resolve().parent / "skills_data"
    if pkg_bundled.is_dir():
        return pkg_bundled
    pkg_root = Path(__file__).resolve().parents[2]
    candidate = pkg_root / "skills"
    if candidate.is_dir():
        return candidate
    return Path.cwd() / "skills"


def skill_names_for_device(device: DeviceInfo) -> tuple[str, ...]:
    """Return ordered hardware + profiling skill names matching a DeviceInfo."""
    arch_low = device.arch.lower()
    exact = _DEFAULT_SKILL_MAP.get((device.vendor, arch_low))
    if exact:
        return exact
    if device.vendor == "amd_rocm":
        if arch_low.startswith("gfx11"):
            return ("amd-strix-halo-gfx1151", "rocm-profiling")
        if arch_low.startswith("gfx12"):
            return ("amd-r9700-gfx1201", "rocm-profiling")
        if arch_low.startswith("gfx9"):
            return ("amd-mi300x-gfx942", "rocm-profiling")
        return ("rocm-profiling",)
    if device.vendor == "metax_maca":
        return ("metax-c550-maca",)
    return ()


def load_skill_texts(
    skill_names: Sequence[str],
    *,
    skills_root: Path | None = None,
    max_chars_per_skill: int = 8000,
) -> dict[str, str]:
    """Load requested ``skills/<name>/SKILL.md`` files into a name -> text dict."""
    root = skills_root if skills_root is not None else default_skills_root()
    loaded: dict[str, str] = {}
    for name in skill_names:
        skill_file = root / name / "SKILL.md"
        if skill_file.is_file():
            text = skill_file.read_text(encoding="utf-8").strip()
            if len(text) > max_chars_per_skill:
                text = text[:max_chars_per_skill] + "\n...[truncated]..."
            loaded[name] = text
    return loaded


def build_skill_prompt_block(
    device: DeviceInfo,
    *,
    extra_skills: Sequence[str] = (),
    skills_root: Path | None = None,
) -> str:
    """Assemble a concise hardware-skill injection block for LLM kernel proposers."""
    ordered: list[str] = []
    for name in (*skill_names_for_device(device), *extra_skills):
        if name not in ordered:
            ordered.append(name)
    texts = load_skill_texts(ordered, skills_root=skills_root)
    if not texts:
        return ""
    sections = [
        f"### Hardware Skill: {name}\n{content}" for name, content in texts.items()
    ]
    return "\n\n".join(sections)
