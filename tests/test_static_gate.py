# Copyright 2026 OpenKDA Contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Stage 0 AST static anti-cheat gate (including adversarial bypasses)."""

from __future__ import annotations

from openkda.judge.static_gate import check_source


def test_static_gate_accepts_valid_pure_triton_kernel():
    src = """
import triton
import triton.language as tl

@triton.jit
def _add_kernel(x_ptr, y_ptr, n):
    pid = tl.program_id(0)
    tl.store(y_ptr + pid, tl.load(x_ptr + pid))

def run(x):
    _add_kernel[(1,)](x, x, 1)
    return x
"""
    res = check_source(src, policy="pure_triton")
    assert res.passed is True
    assert res.has_entrypoint is True
    assert res.has_kernel_decorator is True
    assert len(res.source_sha256) == 64


def test_static_gate_rejects_sdpa_and_library_shortcuts():
    src = """
import torch.nn.functional as F
import triton
import triton.language as tl

@triton.jit
def _k(x_ptr):
    pid = tl.program_id(0)

def run(q, k, v):
    _k[(1,)](q)
    return F.scaled_dot_product_attention(q, k, v)
"""
    res = check_source(src, policy="pure_triton")
    assert res.passed is False
    codes = {v.code for v in res.violations}
    assert "FORBIDDEN_CALL" in codes or "FORBIDDEN_ATTR" in codes


def test_static_gate_rejects_torch_ops_flashinfer_and_subprocess():
    src = """
import subprocess
import flashinfer
import torch

def prepare():
    pass

def run(x):
    subprocess.run(["echo", "hi"])
    return torch.ops.aten.add(x, x)
"""
    res = check_source(src, policy="permissive")
    assert res.passed is False
    codes = {v.code for v in res.violations}
    assert "FORBIDDEN_IMPORT" in codes
    assert "FORBIDDEN_HOOK" in codes
    assert "FORBIDDEN_CALL" in codes
    assert "FORBIDDEN_ATTR" in codes


def test_static_gate_rejects_all_adversarial_bypasses():
    # 1. Dotted import must NOT overwrite `aliases["torch"]`
    dotted = """
import torch
import torch.nn.functional
def run(x):
    return torch.ops.aten.add(x, x)
"""
    assert check_source(dotted, policy="permissive").passed is False

    # 2. Fake local `class triton` without importing triton
    fake_cls = """
class triton:
    jit = staticmethod(lambda fn: fn)

@triton.jit
def _fake(x):
    return x

def run(x):
    return _fake(x)
"""
    assert check_source(fake_cls, policy="pure_triton").passed is False

    # 3. Local variable aliasing of SDPA
    aliased = """
import torch.nn.functional as F
def run(q, k, v):
    fn = F.scaled_dot_product_attention
    return fn(q, k, v)
"""
    assert check_source(aliased, policy="permissive").passed is False

    # 4. Dynamic getattr evasion
    dyn = """
import torch.nn.functional as F
def run(q, k, v):
    return getattr(F, "scaled_dot_product_attention")(q, k, v)
"""
    assert check_source(dyn, policy="permissive").passed is False

    # 5. Star import bypass
    star = """
from torch.ops.aten import *
def run(x):
    return add(x, x)
"""
    res_star = check_source(star, policy="permissive")
    assert res_star.passed is False
    assert any(v.code == "FORBIDDEN_STAR_IMPORT" for v in res_star.violations)

    # 6. Decoy unused stub @triton.jit
    decoy = """
import triton
@triton.jit
def _decoy():
    pass
def run(x):
    return x
"""
    assert check_source(decoy, policy="pure_triton").passed is False

    # 7. OS / sys / pathlib judge-forgery imports blocked
    forgery = """
import os, sys, pathlib
def run(x):
    return x
"""
    assert check_source(forgery, policy="permissive").passed is False


def test_static_gate_allows_legitimate_method_eval_and_compile():
    src = """
import re
def run(x):
    pat = re.compile("abc")
    return x
"""
    assert check_source(src, policy="permissive").passed is True


def test_static_gate_rejects_syntax_error_and_missing_entrypoint():
    bad_syntax = check_source("def run(:\n  pass\n", policy="permissive")
    assert bad_syntax.passed is False
    assert bad_syntax.violations[0].code == "SYNTAX_ERROR"

    no_entry = check_source("def helper(x):\n    return x\n", policy="permissive")
    assert no_entry.passed is False
    assert any(v.code == "MISSING_ENTRYPOINT" for v in no_entry.violations)
