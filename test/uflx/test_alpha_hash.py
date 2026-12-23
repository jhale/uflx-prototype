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
from uflx.arithmetic import conjugate, num
from uflx.calculus import directional_derivative
from uflx.forms import form, function
from uflx.nodes import ComponentTensor, DirectionalDerivative, Form, IndexSum
from uflx.tensors import component_tensor, index, index_sum, tensor

from .spaces import space


@pytest.mark.parametrize("kind", ["form", "tensor", "sum", "derivative"])
def test_class_and_factory_share_identity(kind):
    V = space("hash-real", None, scalar_type="real")
    u, v, w = (function(V, s) for s in ("u", "v", "w"))
    i, j = index("i"), index("j")
    a = tensor((num(2), num(3)))
    match kind:
        case "form":
            left, right = Form(u * w, (u,)), form(v * w, (v,))
        case "tensor":
            left, right = ComponentTensor(a[i], (i,)), component_tensor(a[j], (j,))
        case "sum":
            left, right = IndexSum(a[i], (i,)), index_sum(a[j], (j,))
        case "derivative":
            left = DirectionalDerivative(u * u, u, w, w)
            right = directional_derivative(v * v, v, w, w)
    assert left is right


def test_shadowing_grouping_conjugation_and_free_identity():
    V = space("hash-complex", None, scalar_type="complex")
    u, v, w, p = (function(V, s) for s in ("u", "v", "w", "p"))
    left = form(form(u, (v,)) + form(u, (u,)), (u,))
    right = form(form(w, (p,)) + form(p, (p,)), (w,))
    assert left is right
    assert form(u * conjugate(v), (u, conjugate(v))) is form(w * conjugate(p), (w, conjugate(p)))
    pairs = [
        (left, form(form(p, (p,)) + form(p, (p,)), (w,))),
        (form(u * v, (u,)), form(w * p, (w,))),
        (form(u * v, ((u, v),)), form(u * v, (u, v))),
        (form(u * v, (u, conjugate(v))), form(u * v, (u, v))),
        (form(u * v, (u, v)), form(u * v, (v, u))),
    ]
    for a, b in pairs:
        assert a is not b
        assert a.digest != b.digest


@pytest.mark.parametrize("labels", [(1, 1.0), (0.0, -0.0)])
def test_opaque_labels_preserve_numeric_types(labels):
    V = space("hash-labels", None, scalar_type="real")
    a, b = (function(V, ("label", label)) for label in labels)
    assert a.digest != b.digest
    assert form(a, (a,)) is form(b, (b,))
    left = function(V, ("label", Form(a, (a,))))
    right = function(V, ("label", Form(b, (b,))))
    assert left is right


def test_deep_dag_and_cache_reuse(monkeypatch):
    V = space("hash-deep", None, scalar_type="real")
    u, v = function(V, "u"), function(V, "v")
    a, b = u, v
    for _ in range(2000):
        a, b = a + a, b + b
    a, b = form(a, (u,)), form(b, (v,))
    limit = sys.getrecursionlimit()
    assert a is b
    first = a.digest

    def unexpected_rewrite(*args):
        pytest.fail("cached fingerprint traversed the graph again")

    monkeypatch.setattr(locally_nameless, "close", unexpected_rewrite)
    assert b.digest == first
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
        _ = body.digest
        return created - before

    assert work(512, False) == 0
    small, large = work(12, True), work(24, True)
    assert 0 < small < large < 3 * small


def test_cross_process_determinism():
    code = """
from uflx.forms import form, function
from test.uflx.spaces import space
v = function(space('hash', None, scalar_type='real'), 'v')
print(form(v * v, (v,)).digest)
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


@pytest.mark.parametrize("constructor", [component_tensor, index_sum])
def test_rebind_index_fingerprints(constructor):
    i, j = index("i"), index("j")
    a = tensor((num(2), num(3)))
    original = constructor(a[i], (i,))
    assert original is constructor(a[j], (j,))


def test_rebinding_preserves_the_hash_with_a_labelled_free_coefficient():
    V = space("hash-rebind-label", None, scalar_type="real")
    u, v = function(V, "u"), function(V, "v")
    c = function(V, ("library.coefficient", u))
    original = form(c, (u,))
    renamed = form(c, (v,))
    assert original is renamed
    other = function(V, ("library.coefficient", v))
    assert original.digest != form(other, (v,)).digest
