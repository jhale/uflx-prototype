# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Numerical evaluation of gathered indices and external operators."""

import numpy as np

from uflx import nodes
from uflx.arithmetic import num, power
from uflx.calculus import coordinate
from uflx.nodes import EuclideanSpace
from uflx_extensions.external_operators import external_operator
from uflx_extensions.runtime_arrays import runtime_array
from uflx_jax_compiler.interpreter import trace

from ..uflx_extensions.operations import Energy


def test_nested_integer_selectors_use_the_ordinary_indexed_expression():
    i, j = nodes.Index("i"), nodes.Index("j")
    table = runtime_array("cell dofs", (2, 3), dtype=np.int32)
    permutation = runtime_array("permutation", (3,), dtype=np.int32)
    selector = table[i, permutation[j]]
    a = nodes.Tensor((nodes.Float(10.0), nodes.Float(20.0)))[selector]
    assert a.indices == (selector,)
    assert a.free_indices == selector.free_indices == ((i, 2), (j, 3))

    dofs = np.array([[0, 1, 1], [1, 1, 0]], dtype=np.int32)
    order = np.array([2, 0, 1], dtype=np.int32)
    np.testing.assert_array_equal(
        trace(a, table, permutation)(dofs, order), [[20, 10, 20], [10, 20, 20]]
    )
    assert trace(a, table, permutation, i, j)(dofs, order, 1, 0) == 10.0


def test_scalar_and_rectangular_runtime_index_tables():
    cell = runtime_array("cell", shape=(), dtype=np.int32)
    dofmap = runtime_array("dofmap", shape=(2, 3), dtype=np.int32)
    values = nodes.Tensor(tuple(num(value) for value in (10, 20, 30, 40)))
    read = trace(values[dofmap[cell[()], 2]], cell, dofmap)
    cell_dofs = np.array([[0, 1, 2], [2, 1, 3]], dtype=np.int32)
    assert read(np.int32(0), cell_dofs) == 30
    assert read(np.int32(1), cell_dofs) == 40


def test_external_operator_can_read_a_whole_field():
    P = EuclideanSpace((1,), "real")
    x = coordinate(P)[0]
    f = external_operator(Energy(), (x, power(num(2), num(-1))))
    env = {Energy(): lambda field, scale: field(np.array([0.25])) * scale}
    assert trace(f, *env)(*env.values()) == 0.125


def test_external_operator_can_sample_its_field_after_the_call():
    from uflx.forms import apply, form, function

    from ..uflx.spaces import space
    from ..uflx_basix.integrals import D

    V = space("cell field", D, scalar_type="real")
    u, v = function(V, "u"), function(V, "v")
    fields = []

    def remember(field, scale):
        fields.append(field)
        return scale

    energy = external_operator(Energy(), (v, num(1)))
    expression = apply(form(energy, (v,)), (u,))
    kernel = trace(expression, Energy(), u)
    for coefficient in (lambda p: p[0], lambda p: 2 + p[0]):
        assert kernel(remember, coefficient) == 1

    # Each saved operand retains the coefficient selected by the caller.
    assert [field(np.array([0.25, 0.25])) for field in fields] == [0.25, 2.25]
