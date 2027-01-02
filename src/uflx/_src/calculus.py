# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from collections.abc import Callable
from typing import TypeAlias, TypeVar, overload

from . import nodes, types
from .binding.occurrence import occurs
from .binding.scope import open_scope
from .forms import apply, compose, explicit_operator, operator, variable
from .indices import derived_index, derived_indices
from .nodes.arguments import map_argument
from .nodes.domains import (
    ambient_dimension,
    coordinate_shape,
    is_spatial_domain,
)
from .tensors import index_sum, permutation_tensor

_Fields: TypeAlias = types.Argument[nodes.AbstractExpression]
_Op = TypeVar("_Op", bound=nodes.AbstractExpression)


def coordinate(domain: types.SpatialDomain) -> nodes.AbstractExpression:
    """Restrict the ambient identity map to the domain."""
    from .spaces import euclidean_space

    x = variable(("coordinate", domain), euclidean_space(*coordinate_shape(domain)))
    return restrict(operator(x, x), domain)


def constant_field(
    value: nodes.AbstractExpression, domain: types.SpatialDomain
) -> nodes.AbstractExpression:
    """Restrict the constant map x ↦ value to the given domain."""
    from .spaces import euclidean_space

    # A predicate cannot be the body of a numerical operator.
    if isinstance(value, nodes.LessThan):
        from .arithmetic import less_than

        return less_than(constant_field(value.first, domain), value.second)

    # Keep ordinary arguments outside the map binding the spatial point.
    if value.argument_spaces != ():
        args = tuple(
            variable(("uflx.parameter", value, i), space)
            for i, space in enumerate(value.argument_spaces)
        )
        body = (
            value.expand_application(args) if isinstance(value, nodes.Zero) else apply(value, *args)
        )
        return operator(constant_field(body, domain), *args)

    x = variable(("uflx.constant", domain, value), euclidean_space(*coordinate_shape(domain)))
    return restrict(operator(value, x), domain)


def restrict(
    expression: nodes.AbstractExpression, domain: types.SpatialDomain
) -> nodes.AbstractExpression:
    """Restrict an ambient map to a region or a parent field to its facet.

    A restriction supplies no side information. Use geometry.traces for
    independent one-sided limits of a field on an interior facet.
    """
    if not is_spatial_domain(domain):
        raise TypeError("Expected a spatial domain")

    source = expression.domain
    if source is None:
        op = explicit_operator(expression)

        # Restricting x ↦ u(x) recovers u only on its original domain.
        match op.opened:
            case (nodes.Application(operator=u, point=point), (nodes.Variable() as x,)) if (
                point is x and u.domain == domain and not occurs(x, u)
            ):
                return u
            case _:
                return nodes.Restriction(op, domain)

    if expression.argument_spaces != ():
        raise ValueError("Expected a field without open arguments")

    if source == domain:
        return expression

    if not isinstance(domain, nodes.Domain) or source not in (*domain.parents, domain.ambient):
        raise ValueError("Cannot restrict a field to an unrelated domain")

    if isinstance(expression, nodes.Restriction):
        return nodes.Restriction(expression.operator, domain)

    return compose(expression, coordinate(domain))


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
    variable: types.Argument[nodes.Variable],
    direction: types.Argument[nodes.AbstractExpression],
    *,
    at: types.Argument[nodes.AbstractExpression] | None = None,
) -> nodes.DirectionalDerivative:
    """Differentiate along direction, evaluating at the variable unless at is supplied."""
    point = variable if at is None else at
    return nodes.DirectionalDerivative(expression, variable, point, direction)


def linearize(residual: nodes.Operator, wrt: nodes.Variable) -> nodes.Operator:
    """Return B(h, v) = D R(u; v)[h] with the derivative left unexpanded.

    The differentiation variable must be real. For a complex variable use
    complex_derivative_parts to obtain its linear and antilinear contributions.
    B.opened.arguments gives the perturbation and test slots, in order. Use apply
    to fill either or both slots.
    """
    if wrt.scalar_type != "real":
        raise ValueError("linearize requires a real variable; use complex_derivative_parts")

    view = open_scope(residual)
    if len(view.arguments) != 1 or not isinstance(view.arguments[0], nodes.Variable):
        raise ValueError("expected a residual with one test function")

    if view.body.argument_spaces != () or residual.value_shape != ():
        raise ValueError("expected a scalar residual with one test slot")

    test = view.arguments[0]
    direction = variable(("uflx.linearize", residual, wrt), wrt.space)
    derivative = directional_derivative(residual, wrt, direction)

    # Keep the test value outside the derivative, including when it depends on wrt.
    return operator(apply(derivative, test), direction, test)


def integral(
    expression: nodes.AbstractExpression,
    integration_domain: types.SpatialDomain,
) -> nodes.Integral:
    """Integrate componentwise over a domain or one factor of a product."""
    return nodes.Integral(expression, integration_domain)


def expand_divergence(
    f: nodes.AbstractExpression, P: types.SpatialDomain
) -> nodes.AbstractExpression:
    # The value of Divergence(f, P), the last axis of f contracted with the axis of the gradient.
    k = derived_index("uflx.divergence", f, P)
    return index_sum(gradient(f, P)[..., k, k], k)


def expand_curl(f: nodes.AbstractExpression, P: types.SpatialDomain) -> nodes.AbstractExpression:
    j, k = derived_indices("uflx.curl", (f, P), 2)
    epsilon = permutation_tensor(ambient_dimension(P))
    return index_sum(epsilon[..., j, k] * gradient(f, P)[k, j], j, k)
