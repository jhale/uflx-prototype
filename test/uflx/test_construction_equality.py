# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Exact identity checks shared by reconstruction and alpha comparison."""

import pytest

from uflx._src.algorithms.reconstruction import rebuild_fields
from uflx._src.nodes.base import construction_encoding, construction_equal
from uflx.binding import alpha_equivalent
from uflx.forms import function
from uflx.nodes import Form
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
    original = function(V, ("label", first))
    expected = function(V, ("label", second))
    assert original is not expected
    (label,) = original.labels
    assert rebuild_fields(original, {label: ("label", second)}) is expected
    assert rebuild_fields(original, {label: ("label", first)}) is original


def test_embedded_nodes_are_not_alpha_normalised():
    V = space("opaque-construction", None, scalar_type="real")
    u, v = function(V, "u"), function(V, "v")
    a, b = Form(u, (u,)), Form(v, (v,))
    assert alpha_equivalent(a, b)
    assert not construction_equal(("label", a), ("label", b))


def test_deep_tuples_use_a_work_stack():
    left, same, different = 1, 1, 1.0
    for _ in range(2000):
        left, same, different = (left,), (same,), (different,)
    assert construction_equal(left, same)
    assert not construction_equal(left, different)
