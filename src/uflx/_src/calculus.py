# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from collections.abc import Callable
from functools import reduce
from operator import add
from typing import cast, overload

from . import nodes, types
from .binding.scope import open_scope
from .forms import form, function, partial
from .indices import derived_index, derived_indices
from .maps import Subentity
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
    *,
    at: types.Argument[nodes.AbstractExpression] | None = None,
) -> nodes.DirectionalDerivative: ...


@overload
def directional_derivative(
    builder: Callable[[nodes.Function], nodes.AbstractExpression],
    /,
    *,
    at: nodes.Function,
    direction: nodes.AbstractExpression,
) -> nodes.DirectionalDerivative: ...


def directional_derivative(
    expression: nodes.AbstractExpression | Callable[[nodes.Function], nodes.AbstractExpression],
    variable: types.Argument[nodes.Function] | None = None,
    direction: types.Argument[nodes.AbstractExpression] | None = None,
    *,
    at: types.Argument[nodes.AbstractExpression] | None = None,
) -> nodes.DirectionalDerivative:
    """Differentiate along direction, evaluating at the variable unless at is supplied.

    A callable binds one fresh function in the space of the evaluation point.
    """
    if isinstance(expression, nodes.AbstractExpression):
        if variable is None or direction is None:
            raise TypeError("expected a variable and a direction")
        return nodes.DirectionalDerivative(
            expression, variable, variable if at is None else at, direction
        )

    from .scoped_builders import stage_derivative

    if (
        variable is not None
        or not isinstance(at, nodes.Function)
        or not isinstance(direction, nodes.AbstractExpression)
    ):
        raise TypeError("a builder requires at=<function> and direction=<expression>")
    return stage_derivative(expression, at=at, direction=direction)


def linearize(residual: nodes.Form, wrt: nodes.Function) -> nodes.Form:
    """Return B(h, v) = D R(u; v)[h] with the derivative left unexpanded.

    The differentiation variable must be real. For a complex variable use
    complex_derivative_parts to obtain its linear and antilinear contributions.
    B.opened.arguments gives the perturbation and test slots, in order. Use partial
    to fill either or both slots.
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
    return form(partial(derivative, test), direction, test)


_Region = types.SpatialDomain | Subentity


@overload
def integral(
    expression: nodes.AbstractExpression, integration_domain: _Region
) -> nodes.Integral: ...


@overload
def integral(
    expression: tuple[nodes.AbstractExpression, ...],
    integration_domain: tuple[_Region, ...],
) -> nodes.AbstractExpression: ...


def integral(
    expression: nodes.AbstractExpression | tuple[nodes.AbstractExpression, ...],
    integration_domain: _Region | tuple[_Region, ...],
) -> nodes.AbstractExpression:
    """Integrate one expression or sum corresponding integrals.

    ``integral(f, (K, L))`` integrates over the Cartesian product.
    ``integral((f, g), (K, L))`` means ``integral(f, K) + integral(g, L)``.
    A subentity supplies the density for its reference trace.
    """
    if isinstance(expression, tuple):
        if not isinstance(integration_domain, tuple):
            raise TypeError("a tuple of integrands requires a tuple of regions")
        if len(expression) == 0 or len(expression) != len(integration_domain):
            raise ValueError("supply one integrand per region and at least one region")
        pairs = zip(expression, integration_domain, strict=True)
        terms: tuple[nodes.AbstractExpression, ...] = tuple(
            integral(f, region) for f, region in pairs
        )
        return reduce(add, terms)
    if isinstance(integration_domain, Subentity):
        from .geometry import density

        return nodes.Integral(
            expression * density(integration_domain), integration_domain.reference
        )
    return nodes.Integral(expression, cast(types.SpatialDomain, integration_domain))


def expand_divergence(
    f: nodes.AbstractExpression, P: types.SpatialDomain
) -> nodes.AbstractExpression:
    # The value of Divergence(f, P), the last axis of f contracted with the axis of the gradient.
    k = derived_index("uflx.divergence", f, P)
    return index_sum(nodes.Gradient(f, P)[..., k, k], k)


def expand_curl(f: nodes.AbstractExpression, P: types.SpatialDomain) -> nodes.AbstractExpression:
    j, k = derived_indices("uflx.curl", (f, P), 2)
    if isinstance(P, nodes.Mesh) and P.dimension == 2 and coordinate_dimension(P) == 3:
        # J ε Jᵀ / area contracts the ambient gradient against the oriented tangent plane.
        law = nodes.TransformationLaw(("contravariant", "contravariant"), 1)
        epsilon = nodes.PushForward(permutation_tensor(2), P, law)
    else:
        epsilon = permutation_tensor(coordinate_dimension(P))
    return index_sum(epsilon[..., j, k] * nodes.Gradient(f, P)[k, j], j, k)
