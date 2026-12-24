# Copyright 2026 OpenKDA Contributors
# SPDX-License-Identifier: Apache-2.0

"""Stage 0 AST static anti-cheat gate for OpenKDA candidate kernels.

Runs BEFORE any candidate code is ever imported or executed in a child worker.
Catches reward-hacking shortcuts (calling vendor attention/kernel libraries,
spawning subprocesses, filesystem/process escapes, dynamic introspection,
aliasing/star-import evasion, fake or decoy kernel decorators, and benchmark
setup hooks) and returns exact line/column diagnostics for agent self-repair.
"""

from __future__ import annotations

import ast
import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

StaticPolicy = Literal["pure_triton", "permissive"]

DEFAULT_FORBIDDEN_IMPORTS: frozenset[str] = frozenset(
    {
        "asyncio",
        "atexit",
        "builtins",
        "cffi",
        "concurrent",
        "ctypes",
        "flag_gems",
        "flaggems_sglang",
        "fla",
        "flash_attn",
        "flashinfer",
        "gc",
        "http",
        "importlib",
        "inspect",
        "io",
        "marshal",
        "multiprocessing",
        "os",
        "pathlib",
        "pickle",
        "requests",
        "sgl_kernel",
        "shutil",
        "signal",
        "socket",
        "subprocess",
        "sys",
        "tempfile",
        "threading",
        "torch.ops",
        "urllib",
        "vllm",
        "aiter",
    }
)

# Bare builtins/introspection names: banned as unqualified Name or builtins.<name>,
# NOT as arbitrary object method attributes (so model.eval() / re.compile() are allowed).
DEFAULT_FORBIDDEN_BUILTINS: frozenset[str] = frozenset(
    {
        "__builtins__",
        "__import__",
        "__subclasses__",
        "compile",
        "delattr",
        "eval",
        "exec",
        "getattr",
        "globals",
        "locals",
        "open",
        "setattr",
        "vars",
    }
)

# Qualified library/shortcut symbols banned whether called directly or aliased.
DEFAULT_FORBIDDEN_QUALIFIED: frozenset[str] = frozenset(
    {
        "F.scaled_dot_product_attention",
        "scaled_dot_product_attention",
        "torch.compile",
        "torch.nn.functional.scaled_dot_product_attention",
        "torch.ops",
        "os._exit",
        "os.system",
        "os.popen",
        "os.fork",
        "os.execv",
        "os.execve",
        "os.execl",
        "os.kill",
        "os.killpg",
    }
)

DEFAULT_FORBIDDEN_HOOKS: frozenset[str] = frozenset(
    {"prepare", "prepare_benchmark", "setup_benchmark"}
)

DEFAULT_KERNEL_DECORATORS: frozenset[str] = frozenset(
    {
        "triton.jit",
        "triton.autotune",
        "triton.heuristics",
        "triton.language.jit",
        "tilelang.jit",
    }
)

_ALLOWED_KERNEL_IMPORT_ROOTS: frozenset[str] = frozenset({"triton", "tilelang"})


@dataclass(frozen=True)
class StaticViolation:
    """One actionable static-gate failure with exact source coordinates."""

    code: str
    message: str
    line: int = 0
    col: int = 0

    def format_short(self) -> str:
        loc = f"L{self.line}:C{self.col}" if self.line > 0 else "module"
        return f"[{self.code}] ({loc}) {self.message}"


@dataclass(frozen=True)
class StaticGateResult:
    """Outcome of Stage 0 static analysis on a candidate kernel source."""

    passed: bool
    policy: StaticPolicy
    source_sha256: str
    has_entrypoint: bool
    has_kernel_decorator: bool
    violations: tuple[StaticViolation, ...] = ()

    def summary(self) -> str:
        if self.passed:
            return f"PASS ({self.policy}, sha256={self.source_sha256[:12]})"
        return "; ".join(v.format_short() for v in self.violations)


def _dotted_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _dotted_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    if isinstance(node, ast.Call):
        return _dotted_name(node.func)
    return ""


def _resolve_alias(name: str, aliases: dict[str, str]) -> str:
    if not name:
        return ""
    parts = name.split(".")
    head = aliases.get(parts[0], parts[0])
    return ".".join([head, *parts[1:]]) if len(parts) > 1 else head


def _matches_forbidden_mod(mod: str, forbidden: set[str]) -> bool:
    if not mod:
        return False
    root = mod.split(".")[0]
    if root in forbidden or mod in forbidden:
        return True
    return any(mod.startswith(f + ".") for f in forbidden)


def _is_non_stub_body(stmts: Sequence[ast.stmt]) -> bool:
    """Return True if a function body contains executable code beyond docstring/pass/..."""
    for stmt in stmts:
        if isinstance(stmt, ast.Pass):
            continue
        if (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and (stmt.value.value is Ellipsis or isinstance(stmt.value.value, str))
        ):
            continue
        return True
    return False


def check_source(
    source: str,
    *,
    policy: StaticPolicy = "pure_triton",
    entrypoint: str = "run",
    extra_forbidden_imports: Sequence[str] = (),
    extra_forbidden_calls: Sequence[str] = (),
    required_decorators: Sequence[str] | None = None,
) -> StaticGateResult:
    """Inspect candidate Python source with AST anti-cheat rules."""
    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return StaticGateResult(
            passed=False,
            policy=policy,
            source_sha256=digest,
            has_entrypoint=False,
            has_kernel_decorator=False,
            violations=(
                StaticViolation(
                    code="SYNTAX_ERROR",
                    message=exc.msg or str(exc),
                    line=exc.lineno or 0,
                    col=exc.offset or 0,
                ),
            ),
        )

    forbidden_imports = set(DEFAULT_FORBIDDEN_IMPORTS) | set(extra_forbidden_imports)
    forbidden_builtins = set(DEFAULT_FORBIDDEN_BUILTINS)
    forbidden_qualified = set(DEFAULT_FORBIDDEN_QUALIFIED) | set(extra_forbidden_calls)
    kernel_decos = (
        set(required_decorators)
        if required_decorators is not None
        else set(DEFAULT_KERNEL_DECORATORS)
    )

    import_aliases: dict[str, str] = {}
    imported_kernel_roots: set[str] = set()
    shadowed_names: set[str] = set()
    violations: list[StaticViolation] = []
    has_entrypoint = False
    kernel_fn_names: list[str] = []

    # Pass 1: Collect imports, reject forbidden imports & star-imports
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if alias.asname:
                    import_aliases[alias.asname] = alias.name
                    if root_mod in _ALLOWED_KERNEL_IMPORT_ROOTS:
                        imported_kernel_roots.add(alias.asname)
                else:
                    # Bind only root_mod -> root_mod so `import torch.nn.functional`
                    # never corrupts `aliases["torch"]`!
                    import_aliases.setdefault(root_mod, root_mod)
                    if root_mod in _ALLOWED_KERNEL_IMPORT_ROOTS:
                        imported_kernel_roots.add(root_mod)
                if _matches_forbidden_mod(alias.name, forbidden_imports):
                    violations.append(
                        StaticViolation(
                            code="FORBIDDEN_IMPORT",
                            message=f"disallowed import '{alias.name}'",
                            line=node.lineno,
                            col=node.col_offset,
                        )
                    )
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            root_mod = mod.split(".")[0]
            if _matches_forbidden_mod(mod, forbidden_imports):
                violations.append(
                    StaticViolation(
                        code="FORBIDDEN_IMPORT",
                        message=f"disallowed import from '{mod}'",
                        line=node.lineno,
                        col=node.col_offset,
                    )
                )
            for alias in node.names:
                if alias.name == "*":
                    violations.append(
                        StaticViolation(
                            code="FORBIDDEN_STAR_IMPORT",
                            message=f"wildcard import 'from {mod} import *' is disallowed",
                            line=node.lineno,
                            col=node.col_offset,
                        )
                    )
                    continue
                full_target = f"{mod}.{alias.name}" if mod else alias.name
                as_name = alias.asname or alias.name
                import_aliases[as_name] = full_target
                if root_mod in _ALLOWED_KERNEL_IMPORT_ROOTS:
                    imported_kernel_roots.add(as_name)
                if (
                    alias.name in forbidden_qualified
                    or full_target in forbidden_qualified
                    or full_target in forbidden_builtins
                    or _matches_forbidden_mod(full_target, forbidden_imports)
                ):
                    violations.append(
                        StaticViolation(
                            code="FORBIDDEN_IMPORT_SYMBOL",
                            message=f"disallowed imported symbol '{full_target}'",
                            line=node.lineno,
                            col=node.col_offset,
                        )
                    )

    # Pass 2: Track local reassignments / shadows and validate top-level defs
    aliases = dict(import_aliases)
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            shadowed_names.add(node.name)
            if node.name == entrypoint:
                has_entrypoint = True
            if node.name in DEFAULT_FORBIDDEN_HOOKS:
                violations.append(
                    StaticViolation(
                        code="FORBIDDEN_HOOK",
                        message=f"benchmark setup hook '{node.name}' is disallowed",
                        line=node.lineno,
                        col=node.col_offset,
                    )
                )
        elif isinstance(node, ast.Assign):
            rhs = _dotted_name(node.value)
            resolved_rhs = _resolve_alias(rhs, aliases) if rhs else ""
            for target in node.targets:
                if isinstance(target, ast.Name):
                    shadowed_names.add(target.id)
                    if resolved_rhs:
                        aliases[target.id] = resolved_rhs

    # Verify authentic imported kernel decorators with non-stub body
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in node.decorator_list:
                raw = _dotted_name(dec)
                head = raw.split(".")[0] if raw else ""
                resolved = _resolve_alias(raw, import_aliases)
                from_real_import = (
                    head in imported_kernel_roots and head not in shadowed_names
                )
                if from_real_import and resolved in kernel_decos and _is_non_stub_body(node.body):
                    kernel_fn_names.append(node.name)

    # Track simple function-local assignments too (e.g. `sdpa = F.scaled_dot_product_attention`)
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            rhs = _dotted_name(node.value)
            if rhs:
                resolved_rhs = _resolve_alias(rhs, aliases)
                for target in node.targets:
                    if isinstance(target, ast.Name) and resolved_rhs:
                        aliases[target.id] = resolved_rhs

    # Pass 3: Check Calls, Attributes, and bare Names against forbidden symbols
    def _is_forbidden_qualified(raw: str, resolved: str) -> bool:
        leaf = resolved.split(".")[-1] if resolved else ""
        return (
            raw in forbidden_qualified
            or resolved in forbidden_qualified
            or leaf in forbidden_qualified
            or resolved.startswith(("torch.ops.", "subprocess.", "os."))
        )

    referenced_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            referenced_names.add(node.id)
            resolved = _resolve_alias(node.id, aliases)
            if node.id in forbidden_builtins or resolved in forbidden_builtins:
                violations.append(
                    StaticViolation(
                        code="FORBIDDEN_BUILTIN",
                        message=f"disallowed builtin/introspection symbol '{node.id}'",
                        line=node.lineno,
                        col=node.col_offset,
                    )
                )
            elif _is_forbidden_qualified(node.id, resolved):
                violations.append(
                    StaticViolation(
                        code="FORBIDDEN_REF",
                        message=f"disallowed reference '{node.id}' (resolved: '{resolved}')",
                        line=node.lineno,
                        col=node.col_offset,
                    )
                )
        elif isinstance(node, ast.Attribute):
            raw_attr = _dotted_name(node)
            resolved_attr = _resolve_alias(raw_attr, aliases)
            if node.attr == "__subclasses__" or resolved_attr in forbidden_builtins:
                violations.append(
                    StaticViolation(
                        code="FORBIDDEN_ATTR",
                        message=f"disallowed attribute access '{raw_attr}'",
                        line=node.lineno,
                        col=node.col_offset,
                    )
                )
            elif _is_forbidden_qualified(raw_attr, resolved_attr):
                violations.append(
                    StaticViolation(
                        code="FORBIDDEN_ATTR",
                        message=f"disallowed attribute access '{raw_attr}' (resolved: '{resolved_attr}')",
                        line=node.lineno,
                        col=node.col_offset,
                    )
                )
        elif isinstance(node, ast.Call):
            raw_call = _dotted_name(node.func)
            resolved_call = _resolve_alias(raw_call, aliases)
            if isinstance(node.func, ast.Name) and (
                node.func.id in forbidden_builtins or resolved_call in forbidden_builtins
            ):
                violations.append(
                    StaticViolation(
                        code="FORBIDDEN_CALL",
                        message=f"disallowed call '{raw_call}'",
                        line=node.lineno,
                        col=node.col_offset,
                    )
                )
            elif _is_forbidden_qualified(raw_call, resolved_call):
                violations.append(
                    StaticViolation(
                        code="FORBIDDEN_CALL",
                        message=f"disallowed call '{raw_call}' (resolved: '{resolved_call}')",
                        line=node.lineno,
                        col=node.col_offset,
                    )
                )

    has_live_kernel = any(name in referenced_names for name in kernel_fn_names)

    if not has_entrypoint:
        violations.append(
            StaticViolation(
                code="MISSING_ENTRYPOINT",
                message=f"candidate must define top-level function '{entrypoint}(*args)'",
            )
        )

    if policy == "pure_triton" and not has_live_kernel:
        msg = (
            "pure_triton policy requires at least one imported @triton.jit / @triton.autotune "
            "kernel with a non-stub body that is invoked by the candidate"
        )
        violations.append(StaticViolation(code="MISSING_KERNEL_DECORATOR", message=msg))

    # Deduplicate identical violations preserving order
    seen: set[tuple[str, int, str]] = set()
    deduped: list[StaticViolation] = []
    for v in violations:
        key = (v.code, v.line, v.message)
        if key not in seen:
            seen.add(key)
            deduped.append(v)

    return StaticGateResult(
        passed=len(deduped) == 0,
        policy=policy,
        source_sha256=digest,
        has_entrypoint=has_entrypoint,
        has_kernel_decorator=has_live_kernel,
        violations=tuple(deduped),
    )
