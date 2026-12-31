# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from collections.abc import Callable
from typing import TypeAlias, TypeVar, overload

from . import nodes, types
from .binding.scope import open_scope
from .forms import apply_slots, form, function, partial
from .indices import derived_index, derived_indices
from .nodes.arguments import map_argument
from .nodes.domains import (
    ambient_dimension,
    intrinsic_dimension,
    is_coordinate_target,
    is_point_domain,
    is_spatial_domain,
)
from .nodes.scalar_types import numerical_type
from .tensors import index_sum, permutation_tensor
from .transformations import push_forward, transformation_law

_Fields: TypeAlias = types.Argument[nodes.AbstractExpression]
_Op = TypeVar("_Op", bound=nodes.AbstractExpression)


def coordinate(domain: types.SpatialDomain) -> nodes.Coordinate:
    """Return a point with the domain's coordinate shape."""
    return nodes.Coordinate(domain)


def evaluate_at(
    expression: nodes.AbstractExpression, point: nodes.AbstractExpression | nodes.DomainMap
) -> nodes.Partial:
    """Evaluate a field at one point, retaining any free point indices.

    A point map can select a single factor of a product domain. Integration
    over its singleton source removes that factor from the result.
    """
    from .maps import domain_map, pull_back
    from .spaces import function_space, value_space

    if isinstance(point, nodes.DomainMap):
        mapping = point
    else:
        target = expression.domain
        if not is_coordinate_target(target):
            raise ValueError("expected a field on a named or coordinate domain")

        mapping = domain_map(value_space((0,)), point, target)

    if not is_point_domain(mapping.source):
        raise ValueError("expected a point map from a singleton domain")

    field = pull_back(expression, mapping)
    assert is_spatial_domain(field.domain)
    W = function_space(
        "uflx.point", field.domain, field.value_shape, scalar_type=numerical_type(field.scalar_type)
    )
    return apply_slots(integral_operator(W, mapping.source), (field,))


def _differentiate(
    operator: Callable[[nodes.AbstractExpression, types.SpatialDomain], _Op],
    expression: _Fields,
    domain: types.SpatialDomain | None,
) -> types.Argument[_Op]:
    def derivative(field: nodes.AbstractExpression) -> _Op:
        if domain is not None:
            return operator(field, domain)

        source = field.domain
        if not is_spatial_domain(source):
            raise ValueError("cannot infer a spatial domain for this field")

        return operator(field, source)

    return map_argument(derivative, expression)


@overload
def gradient(
    expression: nodes.AbstractExpression, domain: types.SpatialDomain | None = None
) -> nodes.Gradient: ...


@overload
def gradient(
    expression: tuple[nodes.AbstractExpression, ...], domain: types.SpatialDomain | None = None
) -> tuple[nodes.Gradient, ...]: ...


@overload
def gradient(
    expression: _Fields, domain: types.SpatialDomain | None = None
) -> types.Argument[nodes.Gradient]: ...


def gradient(
    expression: _Fields, domain: types.SpatialDomain | None = None
) -> types.Argument[nodes.Gradient]:
    """Differentiate each field, appending its domain coordinate axes to its value axes."""
    return _differentiate(nodes.Gradient, expression, domain)


@overload
def divergence(
    expression: nodes.AbstractExpression, domain: types.SpatialDomain | None = None
) -> nodes.Divergence: ...


@overload
def divergence(
    expression: tuple[nodes.AbstractExpression, ...], domain: types.SpatialDomain | None = None
) -> tuple[nodes.Divergence, ...]: ...


@overload
def divergence(
    expression: _Fields, domain: types.SpatialDomain | None = None
) -> types.Argument[nodes.Divergence]: ...


def divergence(
    expression: _Fields, domain: types.SpatialDomain | None = None
) -> types.Argument[nodes.Divergence]:
    """Take the divergence of each field over its own domain or one shared domain."""
    return _differentiate(nodes.Divergence, expression, domain)


@overload
def curl(
    expression: nodes.AbstractExpression, domain: types.SpatialDomain | None = None
) -> nodes.Curl: ...


@overload
def curl(
    expression: tuple[nodes.AbstractExpression, ...], domain: types.SpatialDomain | None = None
) -> tuple[nodes.Curl, ...]: ...


@overload
def curl(
    expression: _Fields, domain: types.SpatialDomain | None = None
) -> types.Argument[nodes.Curl]: ...


def curl(
    expression: _Fields, domain: types.SpatialDomain | None = None
) -> types.Argument[nodes.Curl]:
    """Return scalar curl in 2D and vector curl in 3D, field by field.

    On a surface in 3D, supply a three-component field. The result is
    the normal component of its curl, oriented by the ordered cell tangents.
    The assembler is responsible for consistent orientation across cells.
    """
    return _differentiate(nodes.Curl, expression, domain)


def directional_derivative(
    expression: nodes.AbstractExpression,
    variable: types.Argument[nodes.Function],
    direction: types.Argument[nodes.AbstractExpression],
    *,
    at: types.Argument[nodes.AbstractExpression] | None = None,
) -> nodes.DirectionalDerivative:
    """Differentiate along direction, evaluating at the variable unless at is supplied."""
    point = variable if at is None else at
    return nodes.DirectionalDerivative(expression, variable, point, direction)


def linearize(residual: nodes.Form, wrt: nodes.Function) -> nodes.Form:
    """Return B(h, v) = D R(u; v)[h] with the derivative left unexpanded.

    The differentiation variable must be real. For a complex variable use
    complex_derivative_parts to obtain its linear and antilinear contributions.
    B.opened.arguments gives the perturbation and test slots, in order. Use partial
    to fill either or both slots.
    """
    if wrt.scalar_type != "real":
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


def integral_operator(
    integrands: nodes.AbstractSpace, region: types.SpatialDomain
) -> nodes.Integral:
    """Integrate fields componentwise over a specified factor or the full domain."""
    return nodes.Integral(integrands, region)


def integrand_space(functional: nodes.DualSpace | nodes.Form) -> nodes.AbstractSpace:
    """Read the real scalar field space of an integration functional."""
    match functional.argument_spaces:
        case (
            nodes.AbstractSpace(argument_spaces=(), value_shape=(), scalar_type="real") as W,
        ) if is_spatial_domain(W.domain):
            return W
        case _:
            raise ValueError("expected a space of real scalar fields")


def integral(W_star: nodes.DualSpace) -> nodes.Integral:
    """Return the continuous integration functional in the declared dual space."""
    if not isinstance(W_star, nodes.DualSpace):
        raise TypeError("expected the dual space of the integrands")

    W = integrand_space(W_star)
    assert is_spatial_domain(W.domain)
    return integral_operator(W, W.domain)


def expand_divergence(
    f: nodes.AbstractExpression, P: types.SpatialDomain
) -> nodes.AbstractExpression:
    # The value of Divergence(f, P), the last axis of f contracted with the axis of the gradient.
    k = derived_index("uflx.divergence", f, P)
    return index_sum(gradient(f, P)[..., k, k], k)


def expand_curl(f: nodes.AbstractExpression, P: types.SpatialDomain) -> nodes.AbstractExpression:
    if isinstance(P, nodes.Domain) and P.dimension < P.geometric_dimension:
        # The ordered tangents are only known when a chart is supplied.
        return curl(f, P)

    j, k = derived_indices("uflx.curl", (f, P), 2)
    if isinstance(P, nodes.Chart) and intrinsic_dimension(P) == 2 and ambient_dimension(P) == 3:
        # J ε Jᵀ / area contracts the ambient gradient against the oriented tangent plane.
        law = transformation_law(("contravariant", "contravariant"), 1)
        epsilon = push_forward(permutation_tensor(2), P, law)
    else:
        epsilon = permutation_tensor(ambient_dimension(P))

    return index_sum(epsilon[..., j, k] * gradient(f, P)[k, j], j, k)
