# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Metadata and DAG-sharing regressions for lexical alpha comparison."""

import sys

import pytest

from uflx.arithmetic import num
from uflx.forms import operator, variable
from uflx.nodes import Operator
from uflx.tensors import index

from .spaces import space


def test_rebinding_preserves_a_free_functions_label():
    V = space("alpha-labels", None, scalar_type="real")
    u, v = variable("u", V), variable("v", V)
    c = variable(("library.coefficient", u), V)
    left = operator(c, u)
    right = operator(c, v)
    assert right.opened.body is c
    assert left is right
    other = variable(("library.coefficient", v), V)
    assert left is not operator(other, v)


@pytest.mark.parametrize("kind", ["variable", "index"])
@pytest.mark.parametrize(
    ("first", "second"),
    [
        (("tag", 1), ("tag", 1.0)),
        (("tag", 0.0), ("tag", -0.0)),
        (("tag", (1,)), ("tag", (1.0,))),
        (("uflx.rename", 1), ("uflx.rename", 1.0)),
    ],
)
def test_free_labels_preserve_exact_construction_identity(kind, first, second):
    V = space("alpha-label-identity", None, scalar_type="real")
    make = (lambda label: variable(label, V)) if kind == "variable" else index
    left, right = make(first), make(second)
    assert left is not right
    assert left is make(first)
    if kind == "variable":
        # Once bound, the spelling of these labels must still be immaterial.
        assert operator(left, left) is operator(right, right)


def test_labels_receive_already_closed_binders():
    V = space("alpha-opaque-label", None, scalar_type="real")
    u, v = variable("u", V), variable("v", V)
    f, g = Operator(u, (u,), ()), Operator(v, (v,), ())
    assert f is g
    assert variable(("label", f), V) is variable(("label", g), V)
    assert variable(("label", f), V) is not variable(("label", Operator(u, (v,), ())), V)


def test_composite_expressions_share_identity():
    V = space("alpha-composite", None, scalar_type="real")
    u, v = variable("u", V), variable("v", V)
    shared = num(3) * num(4)
    assert shared * Operator(u, (u,), ()) is shared * Operator(v, (v,), ())
    assert shared * Operator(u, (u,), ()) is not shared * Operator(u, (v,), ())


def test_deep_shared_graph_without_changing_recursion_limit():
    V = space("alpha-deep", None, scalar_type="real")
    u, v, w = (variable(name, V) for name in ("u", "v", "w"))
    left, right, wrong = u, v, w
    for _ in range(2000):
        left, right, wrong = left + left, right + right, wrong + wrong
    limit = sys.getrecursionlimit()
    assert operator(left, u) is operator(right, v)
    assert operator(left, u) is not operator(wrong, v)
    assert sys.getrecursionlimit() == limit


def test_shared_nodes_keep_relevant_outer_bindings():
    V = space("alpha-shadowing", None, scalar_type="real")
    u, v, w, p = (variable(name, V) for name in ("u", "v", "w", "p"))
    left = operator(operator(u, v) + operator(u, u), u)
    right = operator(operator(w, p) + operator(p, p), w)
    wrong = operator(operator(p, p) + operator(p, p), w)
    assert left is right
    assert left is not wrong
    assert right is not wrong


def test_renaming_does_not_accumulate_interning_keys():
    from uflx._src.nodes.base import _table

    V = space("alpha-cache", None, scalar_type="real")
    u = variable("u", V)
    f = Operator(u, (u,), ())
    for k in range(100):
        v = variable(("fresh", k), V)
        assert Operator(v, (v,), ()) is f
    assert [key for key, node in _table.items() if node is f] == [(Operator, f.digest)]
