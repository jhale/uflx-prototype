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
from uflx.forms import operator, variable
from uflx.nodes import ComponentTensor, DirectionalDerivative, IndexSum, Operator
from uflx.tensors import component_tensor, index, index_sum, tensor

from .spaces import space


@pytest.mark.parametrize("kind", ["operator", "tensor", "sum", "derivative"])
def test_class_and_factory_share_identity(kind):
    V = space("hash-real", None, scalar_type="real")
    u, v, w = (variable(s, V) for s in ("u", "v", "w"))
    i, j = index("i"), index("j")
    a = tensor((num(2), num(3)))
    match kind:
        case "operator":
            left, right = Operator(u * w, (u,), ()), operator(v * w, v)
        case "tensor":
            left, right = ComponentTensor(a[i], (i,)), component_tensor(a[j], j)
        case "sum":
            left, right = IndexSum(a[i], (i,)), index_sum(a[j], j)
        case "derivative":
            left = DirectionalDerivative(u * u, u, w, w)
            right = directional_derivative(v * v, v, w, at=w)
    assert left is right


def test_shadowing_grouping_conjugation_and_free_identity():
    V = space("hash-complex", None, scalar_type="complex")
    u, v, w, p = (variable(s, V) for s in ("u", "v", "w", "p"))
    left = operator(operator(u, v) + operator(u, u), u)
    right = operator(operator(w, p) + operator(p, p), w)
    assert left is right
    assert operator(u * conjugate(v), u, conjugate(v)) is operator(
        w * conjugate(p), w, conjugate(p)
    )
    pairs = [
        (left, operator(operator(p, p) + operator(p, p), w)),
        (operator(u * v, u), operator(w * p, w)),
        (operator(u * v, (u, v)), operator(u * v, u, v)),
        (operator(u * v, u, conjugate(v)), operator(u * v, u, v)),
        (operator(u * v, u, v), operator(u * v, v, u)),
    ]
    for a, b in pairs:
        assert a is not b
        assert a.digest != b.digest


@pytest.mark.parametrize("labels", [(1, 1.0), (0.0, -0.0)])
def test_opaque_labels_preserve_numeric_types(labels):
    V = space("hash-labels", None, scalar_type="real")
    a, b = (variable(("label", label), V) for label in labels)
    assert a.digest != b.digest
    assert operator(a, a) is operator(b, b)
    left = variable(("label", Operator(a, (a,), ())), V)
    right = variable(("label", Operator(b, (b,), ())), V)
    assert left is right


def test_deep_dag_and_cache_reuse(monkeypatch):
    V = space("hash-deep", None, scalar_type="real")
    u, v = variable("u", V), variable("v", V)
    a, b = u, v
    for _ in range(2000):
        a, b = a + a, b + b
    a, b = operator(a, u), operator(b, v)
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
    u, v = variable("u", V), variable("v", V)

    created = 0
    original_node = locally_nameless._close_fields

    def counted_node(*args):
        nonlocal created
        created += 1
        return original_node(*args)

    monkeypatch.setattr(locally_nameless, "_close_fields", counted_node)

    def work(count, scoped):
        before = created
        body = num(1) if scoped else u
        for k in range(count):
            body = operator(body, u) + operator(body, v) if scoped else body + variable(str(k), V)
        _ = body.digest
        return created - before

    assert work(512, False) == 0
    small, large = work(12, True), work(24, True)
    assert 0 < small < large < 3 * small


def test_cross_process_determinism():
    code = """
from uflx.forms import operator, variable
from test.uflx.spaces import space
v = variable('v', space('hash', None, scalar_type='real'))
print(operator(v * v, v).digest)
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
    u, v, w, p = (variable(name, V) for name in ("u", "v", "w", "p"))
    match kind:
        case "simple":
            left, right = operator(u * u + w, u), operator(v * v + w, v)
        case "swap":
            left, right = operator(u + num(2) * v, u, v), operator(v + num(2) * u, v, u)
        case "group":
            left, right = operator(u + num(2) * v, (u, v)), operator(w + num(2) * p, (w, p))
        case "conjugate":
            left = operator(u * conjugate(v), u, conjugate(v))
            right = operator(w * conjugate(p), w, conjugate(p))
        case "shadow":
            left = operator(operator(u, w) + operator(u, u), u)
            right = operator(operator(v, w) + operator(u, u), v)
    assert left is right


@pytest.mark.parametrize("constructor", [component_tensor, index_sum])
def test_rebind_index_fingerprints(constructor):
    i, j = index("i"), index("j")
    a = tensor((num(2), num(3)))
    original = constructor(a[i], i)
    assert original is constructor(a[j], j)


def test_rebinding_preserves_the_hash_with_a_labelled_free_coefficient():
    V = space("hash-rebind-label", None, scalar_type="real")
    u, v = variable("u", V), variable("v", V)
    c = variable(("library.coefficient", u), V)
    original = operator(c, u)
    renamed = operator(c, v)
    assert original is renamed
    other = variable(("library.coefficient", v), V)
    assert original.digest != operator(other, v).digest
