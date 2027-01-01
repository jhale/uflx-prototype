# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Exact identity checks for reconstruction."""

import pytest

from uflx._src.algorithms.reconstruction import rebuild_fields
from uflx._src.nodes.base import construction_encoding, construction_equal
from uflx.forms import variable
from uflx.nodes import Operator
from uflx.tensors import index

from .spaces import space


@pytest.mark.parametrize(
    ("left", "right"),
    [
        (1, 1.0),
        (0.0, -0.0),
        (("label", (1,)), ("label", (1.0,))),
        (("label", 0.0), ("label", -0.0)),
        (("label", 2.5), ("label", 2.5)),
        ((1,), (1, 2)),
        (index("i"), index("j")),
        (index("i"), index("i")),
    ],
)
def test_agrees_with_construction_encoding(left, right):
    assert construction_equal(left, right) == (
        construction_encoding(left) == construction_encoding(right)
    )
    assert construction_equal(right, left) == construction_equal(left, right)


@pytest.mark.parametrize(("first", "second"), [(1, 1.0), (0.0, -0.0)])
def test_rebuild_does_not_discard_identity_changes(first, second):
    V = space("construction-equality", None, scalar_type="real")
    original = variable(("label", first), V)
    expected = variable(("label", second), V)
    assert original is not expected
    (label,) = original.labels
    assert rebuild_fields(original, {label: ("label", second)}) is expected
    assert rebuild_fields(original, {label: ("label", first)}) is original


def test_embedded_nodes_use_their_interned_identity():
    V = space("opaque-construction", None, scalar_type="real")
    u, v = variable("u", V), variable("v", V)
    a, b = Operator(u, (u,), ()), Operator(v, (v,), ())
    assert a is b
    assert construction_equal(("label", a), ("label", b))
    assert not construction_equal(("label", a), ("label", Operator(u, (v,), ())))


def test_deep_tuples_use_a_work_stack():
    left, same, different = 1, 1, 1.0
    for _ in range(2000):
        left, same, different = (left,), (same,), (different,)
    assert construction_equal(left, same)
    assert not construction_equal(left, different)
