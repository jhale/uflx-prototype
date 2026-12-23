# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Metadata and DAG-sharing regressions for lexical alpha comparison."""

import sys

import pytest

from uflx.arithmetic import num
from uflx.forms import form, function
from uflx.nodes import Form
from uflx.tensors import index

from .spaces import space


def test_rebinding_preserves_a_free_functions_label():
    V = space("alpha-labels", None, scalar_type="real")
    u, v = function(V, "u"), function(V, "v")
    c = function(V, ("library.coefficient", u))
    left = form(c, (u,))
    right = form(c, (v,))
    assert right.opened.body is c
    assert left is right
    other = function(V, ("library.coefficient", v))
    assert left is not form(other, (v,))


@pytest.mark.parametrize("kind", ["function", "index"])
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
    make = (lambda label: function(V, label)) if kind == "function" else index
    left, right = make(first), make(second)
    assert left is not right
    assert left is make(first)
    if kind == "function":
        # Once bound, the spelling of these labels must still be immaterial.
        assert form(left, (left,)) is form(right, (right,))


def test_labels_receive_already_closed_binders():
    V = space("alpha-opaque-label", None, scalar_type="real")
    u, v = function(V, "u"), function(V, "v")
    f, g = Form(u, (u,)), Form(v, (v,))
    assert f is g
    assert function(V, ("label", f)) is function(V, ("label", g))
    assert function(V, ("label", f)) is not function(V, ("label", Form(u, (v,))))


def test_composite_expressions_share_identity():
    V = space("alpha-composite", None, scalar_type="real")
    u, v = function(V, "u"), function(V, "v")
    shared = num(3) * num(4)
    assert shared * Form(u, (u,)) is shared * Form(v, (v,))
    assert shared * Form(u, (u,)) is not shared * Form(u, (v,))


def test_deep_shared_graph_without_changing_recursion_limit():
    V = space("alpha-deep", None, scalar_type="real")
    u, v, w = (function(V, name) for name in ("u", "v", "w"))
    left, right, wrong = u, v, w
    for _ in range(2000):
        left, right, wrong = left + left, right + right, wrong + wrong
    limit = sys.getrecursionlimit()
    assert form(left, (u,)) is form(right, (v,))
    assert form(left, (u,)) is not form(wrong, (v,))
    assert sys.getrecursionlimit() == limit


def test_shared_nodes_keep_relevant_outer_bindings():
    V = space("alpha-shadowing", None, scalar_type="real")
    u, v, w, p = (function(V, name) for name in ("u", "v", "w", "p"))
    left = form(form(u, (v,)) + form(u, (u,)), (u,))
    right = form(form(w, (p,)) + form(p, (p,)), (w,))
    wrong = form(form(p, (p,)) + form(p, (p,)), (w,))
    assert left is right
    assert left is not wrong
    assert right is not wrong


def test_renaming_does_not_accumulate_interning_keys():
    from uflx._src.nodes.base import _table

    V = space("alpha-cache", None, scalar_type="real")
    u = function(V, "u")
    f = Form(u, (u,))
    for k in range(100):
        v = function(V, ("fresh", k))
        assert Form(v, (v,)) is f
    assert [key for key, node in _table.items() if node is f] == [(Form, f.digest)]
