# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Alpha fingerprints preserve lexical identity and support cache reuse."""

import os
import subprocess
import sys

import pytest

from uflx._src.binding import locally_nameless
from uflx._src.binding.alpha_hash import alpha_hash
from uflx.arithmetic import conjugate, num
from uflx.binding import alpha_equivalent
from uflx.calculus import directional_derivative
from uflx.forms import form, function
from uflx.nodes import Form
from uflx.tensors import component_tensor, index, index_sum, rebind, tensor

from .spaces import space


def assert_same(left, right):
    assert alpha_equivalent(left, right)
    assert alpha_hash(left) == alpha_hash(right)
    assert left.canonical is right.canonical
    assert left.canonical.digest == alpha_hash(left)


@pytest.mark.parametrize("kind", ["form", "tensor", "sum", "derivative"])
def test_all_binders(kind):
    V = space("hash-real", None, scalar_type="real")
    u, v, w = (function(V, s) for s in ("u", "v", "w"))
    i, j = index("i"), index("j")
    a = tensor((num(2), num(3)))
    match kind:
        case "form":
            left, right = form(u * w, (u,)), form(v * w, (v,))
        case "tensor":
            left, right = component_tensor(a[i], (i,)), component_tensor(a[j], (j,))
        case "sum":
            left, right = index_sum(a[i], (i,)), index_sum(a[j], (j,))
        case "derivative":
            left = directional_derivative(u * u, u, w, w)
            right = directional_derivative(v * v, v, w, w)
    assert_same(left, right)
    assert (left is right) == (kind == "form")


def test_shadowing_grouping_conjugation_and_free_identity():
    V = space("hash-complex", None, scalar_type="complex")
    u, v, w, p = (function(V, s) for s in ("u", "v", "w", "p"))
    left = form(form(u, (v,)) + form(u, (u,)), (u,))
    right = form(form(w, (p,)) + form(p, (p,)), (w,))
    assert_same(left, right)
    assert_same(
        form(u * conjugate(v), (u, conjugate(v))), form(w * conjugate(p), (w, conjugate(p)))
    )
    pairs = [
        (left, form(form(p, (p,)) + form(p, (p,)), (w,))),
        (form(u * v, (u,)), form(w * p, (w,))),
        (form(u * v, ((u, v),)), form(u * v, (u, v))),
        (form(u * v, (u, conjugate(v))), form(u * v, (u, v))),
        (form(u * v, (u, v)), form(u * v, (v, u))),
    ]
    for a, b in pairs:
        assert not alpha_equivalent(a, b)
        assert alpha_hash(a) != alpha_hash(b)


@pytest.mark.parametrize("labels", [(1, 1.0), (0.0, -0.0)])
def test_opaque_labels_preserve_numeric_types(labels):
    V = space("hash-labels", None, scalar_type="real")
    a, b = (function(V, ("label", label)) for label in labels)
    assert alpha_hash(a) != alpha_hash(b)
    assert_same(form(a, (a,)), form(b, (b,)))
    assert alpha_hash(function(V, ("label", Form(a, (a,))))) != alpha_hash(
        function(V, ("label", Form(b, (b,))))
    )


def test_deep_dag_and_cache_reuse(monkeypatch):
    V = space("hash-deep", None, scalar_type="real")
    u, v = function(V, "u"), function(V, "v")
    a, b = u, v
    for _ in range(2000):
        a, b = a + a, b + b
    a, b = form(a, (u,)), form(b, (v,))
    limit = sys.getrecursionlimit()
    assert_same(a, b)
    canonical = a.canonical
    first = alpha_hash(a)

    def unexpected_rewrite(*args):
        pytest.fail("cached fingerprint traversed the graph again")

    monkeypatch.setattr(locally_nameless, "_close", unexpected_rewrite)
    assert a.canonical is canonical
    assert alpha_hash(a) == alpha_hash(canonical) == first
    assert sys.getrecursionlimit() == limit


def test_dependency_and_irrelevant_scope_scaling(monkeypatch):
    V = space("hash-scaling", None, scalar_type="real")
    u, v = function(V, "u"), function(V, "v")

    created = 0
    original_node = locally_nameless.nonlabels

    def counted_node(*args):
        nonlocal created
        created += 1
        return original_node(*args)

    monkeypatch.setattr(locally_nameless, "nonlabels", counted_node)

    def work(count, scoped):
        before = created
        body = num(1) if scoped else u
        for k in range(count):
            body = form(body, (u,)) + form(body, (v,)) if scoped else body + function(V, str(k))
        alpha_hash(body)
        return created - before

    for scoped, n in ((True, 12), (False, 512)):
        small, large = work(n, scoped), work(2 * n, scoped)
        assert 0 < small < large < 3 * small


def test_cross_process_determinism():
    code = """
from uflx._src.binding.alpha_hash import alpha_hash
from uflx.forms import form, function
from uflx.nodes import Form
from test.uflx.spaces import space
v = function(space('hash', None, scalar_type='real'), 'v')
print(alpha_hash(form(v * v, (v,))))
"""
    outputs = set()
    for seed in ("1", "42", "random"):
        result = subprocess.run(
            [sys.executable, "-c", code],
            check=True,
            text=True,
            capture_output=True,
            env=os.environ | {"PYTHONHASHSEED": seed},
        )
        outputs.add(result.stdout)
    assert len(outputs) == 1


@pytest.mark.parametrize("kind", ["simple", "swap", "group", "conjugate", "shadow"])
def test_form_fingerprints_ignore_parameter_names(kind):
    V = space("hash-rebind", None, scalar_type="complex")
    u, v, w, p = (function(V, name) for name in ("u", "v", "w", "p"))
    match kind:
        case "simple":
            left, right = form(u * u + w, (u,)), form(v * v + w, (v,))
        case "swap":
            left, right = form(u + num(2) * v, (u, v)), form(v + num(2) * u, (v, u))
        case "group":
            left, right = form(u + num(2) * v, ((u, v),)), form(w + num(2) * p, ((w, p),))
        case "conjugate":
            left = form(u * conjugate(v), (u, conjugate(v)))
            right = form(w * conjugate(p), (w, conjugate(p)))
        case "shadow":
            left = form(form(u, (w,)) + form(u, (u,)), (u,))
            right = form(form(v, (w,)) + form(u, (u,)), (v,))
    assert left is right
    assert_same(left, right)


@pytest.mark.parametrize("constructor", [component_tensor, index_sum])
def test_rebind_index_fingerprints(constructor):
    i, j = index("i"), index("j")
    a = tensor((num(2), num(3)))
    original = constructor(a[i], (i,))
    assert_same(original, rebind(original, {i: j}))


def test_rebinding_preserves_the_hash_with_a_labelled_free_coefficient():
    V = space("hash-rebind-label", None, scalar_type="real")
    u, v = function(V, "u"), function(V, "v")
    c = function(V, ("library.coefficient", u))
    original = form(c, (u,))
    renamed = form(c, (v,))
    assert_same(original, renamed)
    other = function(V, ("library.coefficient", v))
    assert alpha_hash(original) != alpha_hash(form(other, (v,)))
