# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from typing import overload

from . import nodes, types
from .algorithms.names import derived_index, derived_indices
from .algorithms.substitution import freshen
from .forms import apply, form, function
from .nodes.domains import coordinate_dimension
from .tensors import index_sum, permutation_tensor


def coordinate(domain: types.SpatialDomain) -> nodes.Coordinate:
    return nodes.Coordinate(domain)


def gradient(expression: nodes.AbstractExpression, domain: types.SpatialDomain) -> nodes.Gradient:
    return nodes.Gradient(expression, domain)


def divergence(
    expression: nodes.AbstractExpression, domain: types.SpatialDomain
) -> nodes.Divergence:
    return nodes.Divergence(expression, domain)


def curl(expression: nodes.AbstractExpression, domain: types.SpatialDomain) -> nodes.Curl:
    return nodes.Curl(expression, domain)


@overload
def directional_derivative(
    expression: nodes.AbstractExpression,
    variable: types.Argument[nodes.Function],
    direction: types.Argument[nodes.AbstractExpression],
) -> nodes.DirectionalDerivative: ...


@overload
def directional_derivative(
    expression: nodes.AbstractExpression,
    variable: types.Argument[nodes.Function],
    point: types.Argument[nodes.AbstractExpression],
    direction: types.Argument[nodes.AbstractExpression],
) -> nodes.DirectionalDerivative: ...


def directional_derivative(
    expression: nodes.AbstractExpression,
    variable: types.Argument[nodes.Function],
    *values: types.Argument[nodes.AbstractExpression],
    **keywords: types.Argument[nodes.AbstractExpression],
) -> nodes.DirectionalDerivative:
    """Take the directional derivative at the variable itself or at an explicit point."""
    if len(values) == 1 and len(keywords) == 0:
        return nodes.DirectionalDerivative(expression, variable, variable, values[0])
    if values == () and keywords.keys() == {"direction"}:
        return nodes.DirectionalDerivative(expression, variable, variable, keywords["direction"])

    def at(
        point: types.Argument[nodes.AbstractExpression],
        direction: types.Argument[nodes.AbstractExpression],
    ) -> nodes.DirectionalDerivative:
        return nodes.DirectionalDerivative(expression, variable, point, direction)

    return at(*values, **keywords)


def linearize(residual: nodes.Form, wrt: nodes.Function) -> nodes.Form:
    """Return B(h, v) = D R(u; v)[h] with the derivative left unexpanded.

    The differentiation variable must be real. For a complex variable use
    complex_derivative_parts to obtain its linear and antilinear contributions.
    B.arguments gives the perturbation and test slots, in order. Use partial
    to fill either slot or apply to fill both.
    """
    if wrt.scalar_type != types.ScalarType.real:
        raise ValueError("linearize requires a real variable; use complex_derivative_parts")
    if len(residual.arguments) != 1 or not isinstance(residual.arguments[0], nodes.Function):
        raise ValueError("expected a residual with one test function")
    if residual.expression.argument_spaces != () or residual.value_shape != ():
        raise ValueError("expected a scalar residual with one test slot")
    residual = freshen(residual, (wrt,))
    test = residual.arguments[0]
    direction = function(wrt.space, ("uflx.linearize", residual, wrt))
    derivative = directional_derivative(residual, wrt, direction)
    # Keep the test value outside the derivative, including when it depends on wrt.
    return form(apply(derivative, (test,)), (direction, test))


def integral(
    expression: nodes.AbstractExpression, integration_domain: types.SpatialDomain
) -> nodes.Integral:
    return nodes.Integral(expression, integration_domain)


def expand_divergence(
    f: nodes.AbstractExpression, P: types.SpatialDomain
) -> nodes.AbstractExpression:
    # The value of Divergence(f, P), the last axis of f contracted with the axis of the gradient.
    k = derived_index("uflx.divergence", f, P)
    return index_sum(nodes.Gradient(f, P)[..., k, k], (k,))


def expand_curl(f: nodes.AbstractExpression, P: types.SpatialDomain) -> nodes.AbstractExpression:
    j, k = derived_indices("uflx.curl", (f, P), 2)
    epsilon = permutation_tensor(coordinate_dimension(P))
    return index_sum(epsilon[..., j, k] * nodes.Gradient(f, P)[k, j], (j, k))
