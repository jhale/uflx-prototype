# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from typing import overload

from . import nodes, types
from .binding.scope import open_scope
from .forms import apply, form, function
from .indices import derived_index, derived_indices
from .nodes.domains import coordinate_dimension
from .tensors import index_sum, permutation_tensor


def coordinate(domain: types.SpatialDomain) -> nodes.Coordinate:
    """Return a point with the domain's coordinate shape."""
    return nodes.Coordinate(domain)


def gradient(expression: nodes.AbstractExpression, domain: types.SpatialDomain) -> nodes.Gradient:
    """Differentiate with respect to the point, appending its axes to the value axes."""
    return nodes.Gradient(expression, domain)


def divergence(
    expression: nodes.AbstractExpression, domain: types.SpatialDomain
) -> nodes.Divergence:
    return nodes.Divergence(expression, domain)


def curl(expression: nodes.AbstractExpression, domain: types.SpatialDomain) -> nodes.Curl:
    """Return scalar curl in 2D and vector curl in 3D.

    On a surface mesh in 3D, supply a three-component field. The result is
    the normal component of its curl, oriented by the ordered cell tangents.
    The assembler is responsible for consistent orientation across cells.
    """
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

    def at(
        point: types.Argument[nodes.AbstractExpression],
        direction: types.Argument[nodes.AbstractExpression],
    ) -> nodes.DirectionalDerivative:
        return nodes.DirectionalDerivative(expression, variable, point, direction)

    if len(values) == 1 and len(keywords) == 0:
        return at(variable, values[0])
    if values == () and keywords.keys() == {"direction"}:
        return at(variable, keywords["direction"])
    return at(*values, **keywords)


def linearize(residual: nodes.Form, wrt: nodes.Function) -> nodes.Form:
    """Return B(h, v) = D R(u; v)[h] with the derivative left unexpanded.

    The differentiation variable must be real. For a complex variable use
    complex_derivative_parts to obtain its linear and antilinear contributions.
    B.opened.arguments gives the perturbation and test slots, in order. Use partial
    to fill either slot or apply to fill both.
    """
    if wrt.scalar_type != types.ScalarType.real:
        raise ValueError("linearize requires a real variable; use complex_derivative_parts")
    view = open_scope(residual)
    if len(view.arguments) != 1 or not isinstance(view.arguments[0], nodes.Function):
        raise ValueError("expected a residual with one test function")
    if view.body.argument_spaces != () or residual.value_shape != ():
        raise ValueError("expected a scalar residual with one test slot")
    test = view.arguments[0]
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
    if isinstance(P, nodes.Mesh) and P.dimension == 2 and coordinate_dimension(P) == 3:
        # J ε Jᵀ / area contracts the ambient gradient against the oriented tangent plane.
        law = nodes.TransformationLaw(("contravariant", "contravariant"), 1)
        epsilon = nodes.PushForward(permutation_tensor(2), P, law)
    else:
        epsilon = permutation_tensor(coordinate_dimension(P))
    return index_sum(epsilon[..., j, k] * nodes.Gradient(f, P)[k, j], (j, k))
