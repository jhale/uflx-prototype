# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from typing import TYPE_CHECKING, overload

from .algorithms.names import derived_index, derived_indices
from .algorithms.substitution import freshen
from .forms import apply, form, function
from .nodes import (
    Coordinate,
    Curl,
    DirectionalDerivative,
    Divergence,
    Form,
    Function,
    Gradient,
    Integral,
    ScalarType,
)
from .nodes.domains import SpatialDomain, coordinate_dimension
from .tensors import index_sum, permutation_tensor
from .typing import Argument

if TYPE_CHECKING:
    from .nodes.expressions import AbstractExpression


def coordinate(domain: SpatialDomain) -> Coordinate:
    return Coordinate(domain)


def gradient(expression: AbstractExpression, domain: SpatialDomain) -> Gradient:
    return Gradient(expression, domain)


def divergence(expression: AbstractExpression, domain: SpatialDomain) -> Divergence:
    return Divergence(expression, domain)


def curl(expression: AbstractExpression, domain: SpatialDomain) -> Curl:
    return Curl(expression, domain)


@overload
def directional_derivative(
    expression: AbstractExpression,
    variable: Argument[Function],
    direction: Argument[AbstractExpression],
) -> DirectionalDerivative: ...


@overload
def directional_derivative(
    expression: AbstractExpression,
    variable: Argument[Function],
    point: Argument[AbstractExpression],
    direction: Argument[AbstractExpression],
) -> DirectionalDerivative: ...


def directional_derivative(
    expression: AbstractExpression,
    variable: Argument[Function],
    *values: Argument[AbstractExpression],
    **keywords: Argument[AbstractExpression],
) -> DirectionalDerivative:
    """Take the directional derivative at the variable itself or at an explicit point."""
    if len(values) == 1 and len(keywords) == 0:
        return DirectionalDerivative(expression, variable, variable, values[0])
    if values == () and keywords.keys() == {"direction"}:
        return DirectionalDerivative(expression, variable, variable, keywords["direction"])

    def at(
        point: Argument[AbstractExpression],
        direction: Argument[AbstractExpression],
    ) -> DirectionalDerivative:
        return DirectionalDerivative(expression, variable, point, direction)

    return at(*values, **keywords)


def linearize(residual: Form, wrt: Function) -> Form:
    """Return B(h, v) = D R(u; v)[h] with the derivative left unexpanded.

    The differentiation variable must be real. For a complex variable use
    complex_derivative_parts to obtain its linear and antilinear contributions.
    B.arguments gives the perturbation and test slots, in order. Use partial
    to fill either slot or apply to fill both.
    """
    if wrt.scalar_type != ScalarType.real:
        raise ValueError("linearize requires a real variable; use complex_derivative_parts")
    if len(residual.arguments) != 1 or not isinstance(residual.arguments[0], Function):
        raise ValueError("expected a residual with one test function")
    if residual.expression.argument_spaces != () or residual.value_shape != ():
        raise ValueError("expected a scalar residual with one test slot")
    residual = freshen(residual, (wrt,))
    test = residual.arguments[0]
    direction = function(wrt.space, ("uflx.linearize", residual, wrt))
    derivative = directional_derivative(residual, wrt, direction)
    # Keep the test value outside the derivative, including when it depends on wrt.
    return form(apply(derivative, (test,)), (direction, test))


def integral(expression: AbstractExpression, integration_domain: SpatialDomain) -> Integral:
    return Integral(expression, integration_domain)


def expand_divergence(f: AbstractExpression, P: SpatialDomain) -> AbstractExpression:
    # The value of Divergence(f, P), the last axis of f contracted with the axis of the gradient.
    k = derived_index("uflx.divergence", f, P)
    return index_sum(Gradient(f, P)[..., k, k], (k,))


def expand_curl(f: AbstractExpression, P: SpatialDomain) -> AbstractExpression:
    j, k = derived_indices("uflx.curl", (f, P), 2)
    epsilon = permutation_tensor(coordinate_dimension(P))
    return index_sum(epsilon[..., j, k] * Gradient(f, P)[k, j], (j, k))
