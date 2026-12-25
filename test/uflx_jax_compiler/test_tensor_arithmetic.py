# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Tensor arithmetic stays explicit until scalar component lowering."""

import numpy as np
import pytest

from uflx._src.nodes import Division, Inverse, Product, Sum
from uflx._src.optimisation.simplification import expand_for_scalarisation
from uflx._src.passes.contracts import in_core_normal_form
from uflx.algorithms import walk
from uflx.arithmetic import num
from uflx.calculus import directional_derivative
from uflx.forms import form, function, partial
from uflx.passes import apply_derivatives, expand_arithmetic, lower
from uflx.tensors import index, indexed, inverse
from uflx_jax_compiler.interpreter import trace

from ..uflx.library import runtime_array, runtime_extent
from ..uflx.spaces import space


@pytest.mark.parametrize("shape", [(3,), (2, 3), (0,)])
def test_arithmetic_preserves_nodes_and_lowers_values(shape):
    a = runtime_array("a", shape)
    b = runtime_array("b", shape)
    values = np.arange(np.prod(shape)).reshape(shape) + 1.0
    environment = {a: values, b: 2 * values}
    expressions = (a + b, num(3) * a, a * num(3), a / num(2))
    for expression, node in zip(expressions, (Sum, Product, Product, Division), strict=True):
        assert isinstance(expression, node)
        assert expression.value_shape == shape
        assert not in_core_normal_form(expression)
        expanded = expand_arithmetic(expression)
        assert expanded.value_shape == shape
        assert all(
            not e.value_shape for e in walk(expanded) if isinstance(e, Sum | Product | Division)
        )
        np.testing.assert_allclose(
            trace(expanded, *environment)(*environment.values()),
            trace(expression, *environment)(*environment.values()),
        )
        assert expand_arithmetic(expanded) is expanded
        assert lower(expression) is expanded
        assert lower(expanded) is expanded


@pytest.mark.parametrize("shape", [(3, 1), (3, 2), (2, 2)])
def test_optional_pseudoinverse_expansion(shape):
    a = runtime_array("a", shape)
    expression = inverse(a)
    assert lower(expression) is expression
    expanded = expand_for_scalarisation(expression)
    assert (expanded is expression) == (shape[0] == shape[1])
    assert all(
        e.value_shape[0] == e.value_shape[1] for e in walk(expanded) if isinstance(e, Inverse)
    )
    assert expand_for_scalarisation(expanded) is expanded
    values = np.random.default_rng(42).normal(size=shape)
    np.testing.assert_allclose(trace(expanded, a)(values), np.linalg.pinv(values), atol=1e-12)


def test_scalarisation_combines_arithmetic_and_pseudoinverse():
    a = runtime_array("a", (3, 2))
    expression = inverse(a + a) / num(2)
    expanded = expand_for_scalarisation(expression)
    assert expand_for_scalarisation(expanded) is expanded
    assert all(not e.value_shape for e in walk(expanded) if isinstance(e, Sum | Product | Division))
    assert all(e.value_shape == (2, 2) for e in walk(expanded) if isinstance(e, Inverse))
    values = np.random.default_rng(42).normal(size=(3, 2))
    np.testing.assert_allclose(trace(expanded, a)(values), np.linalg.pinv(2 * values) / 2)


def test_symbolic_axes_and_free_indices_survive_expansion():
    n = runtime_extent("n")
    a = runtime_array("a", (n,))
    coefficients = runtime_array("coefficients", (2,))
    i = index("i")
    expression = indexed(coefficients, (i,)) * a
    expanded = expand_arithmetic(expression)
    assert expanded.value_shape == (n,)
    assert expanded.free_indices == ((i, 2),)
    for entry in range(2):
        environment = {
            n: 3,
            a: np.array([1.0, 2.0, 3.0]),
            coefficients: np.array([2.0, 4.0]),
            i: entry,
        }
        np.testing.assert_allclose(
            trace(expanded, *environment)(*environment.values()),
            trace(expression, *environment)(*environment.values()),
        )


def test_tensor_product_derivative_and_action():
    x = function(space("scalar", None, scalar_type="real"), "x")
    v = function(space("vector", None, (2,), scalar_type="real"), "v")
    expression = x * v
    derivative = apply_derivatives(directional_derivative(expression, x, num(2), num(1)))
    values = {v: np.array([3.0, 5.0])}
    np.testing.assert_allclose(trace(lower(derivative), *values)(*values.values()), values[v])
    applied = partial(form(expression, (x,)), num(4))
    np.testing.assert_allclose(trace(lower(applied), *values)(*values.values()), 4 * values[v])
