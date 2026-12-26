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
from .forms import form, function, partial
from .indices import derived_index, derived_indices
from .maps import Interface, Subentity, as_domain
from .meshes import push_forward, transformation_law
from .nodes.arguments import map_argument
from .nodes.domains import ambient_dimension, intrinsic_dimension, is_spatial_domain
from .tensors import index_sum, permutation_tensor

_Domain: TypeAlias = types.SpatialDomain | Subentity | Interface
_Fields: TypeAlias = types.Argument[nodes.AbstractExpression]
_Op = TypeVar("_Op", bound=nodes.AbstractExpression)


def coordinate(domain: _Domain) -> nodes.Coordinate:
    """Return a point with the domain's coordinate shape."""
    return nodes.Coordinate(as_domain(domain))


def _differentiate(
    operator: Callable[[nodes.AbstractExpression, types.SpatialDomain], _Op],
    expression: _Fields,
    domain: _Domain | None,
) -> types.Argument[_Op]:
    common = as_domain(domain) if domain is not None else None

    def derivative(field: nodes.AbstractExpression) -> _Op:
        if common is not None:
            return operator(field, common)
        source = field.domain
        if not is_spatial_domain(source):
            raise ValueError("cannot infer a spatial domain for this field")
        return operator(field, source)

    return map_argument(derivative, expression)


@overload
def gradient(
    expression: nodes.AbstractExpression, domain: _Domain | None = None
) -> nodes.Gradient: ...


@overload
def gradient(
    expression: tuple[nodes.AbstractExpression, ...], domain: _Domain | None = None
) -> tuple[nodes.Gradient, ...]: ...


@overload
def gradient(
    expression: _Fields, domain: _Domain | None = None
) -> types.Argument[nodes.Gradient]: ...


def gradient(expression: _Fields, domain: _Domain | None = None) -> types.Argument[nodes.Gradient]:
    """Differentiate each field, appending its domain coordinate axes to its value axes."""
    return _differentiate(nodes.Gradient, expression, domain)


@overload
def divergence(
    expression: nodes.AbstractExpression, domain: _Domain | None = None
) -> nodes.Divergence: ...


@overload
def divergence(
    expression: tuple[nodes.AbstractExpression, ...], domain: _Domain | None = None
) -> tuple[nodes.Divergence, ...]: ...


@overload
def divergence(
    expression: _Fields, domain: _Domain | None = None
) -> types.Argument[nodes.Divergence]: ...


def divergence(
    expression: _Fields, domain: _Domain | None = None
) -> types.Argument[nodes.Divergence]:
    """Take the divergence of each field over its own domain or one shared domain."""
    return _differentiate(nodes.Divergence, expression, domain)


@overload
def curl(expression: nodes.AbstractExpression, domain: _Domain | None = None) -> nodes.Curl: ...


@overload
def curl(
    expression: tuple[nodes.AbstractExpression, ...], domain: _Domain | None = None
) -> tuple[nodes.Curl, ...]: ...


@overload
def curl(expression: _Fields, domain: _Domain | None = None) -> types.Argument[nodes.Curl]: ...


def curl(expression: _Fields, domain: _Domain | None = None) -> types.Argument[nodes.Curl]:
    """Return scalar curl in 2D and vector curl in 3D, field by field.

    On a surface mesh in 3D, supply a three-component field. The result is
    the normal component of its curl, oriented by the ordered cell tangents.
    The assembler is responsible for consistent orientation across cells.
    """
    return _differentiate(nodes.Curl, expression, domain)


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


def integral(
    expression: nodes.AbstractExpression,
    integration_domain: _Domain,
) -> nodes.Integral:
    """Integrate over a domain. A subentity denotes its physical mesh."""
    return nodes.Integral(expression, as_domain(integration_domain))


def expand_divergence(
    f: nodes.AbstractExpression, P: types.SpatialDomain
) -> nodes.AbstractExpression:
    # The value of Divergence(f, P), the last axis of f contracted with the axis of the gradient.
    k = derived_index("uflx.divergence", f, P)
    return index_sum(gradient(f, P)[..., k, k], k)


def expand_curl(f: nodes.AbstractExpression, P: types.SpatialDomain) -> nodes.AbstractExpression:
    j, k = derived_indices("uflx.curl", (f, P), 2)
    if isinstance(P, nodes.Mesh) and intrinsic_dimension(P) == 2 and ambient_dimension(P) == 3:
        # J ε Jᵀ / area contracts the ambient gradient against the oriented tangent plane.
        law = transformation_law(("contravariant", "contravariant"), 1)
        epsilon = push_forward(permutation_tensor(2), P, law)
    else:
        epsilon = permutation_tensor(ambient_dimension(P))
    return index_sum(epsilon[..., j, k] * gradient(f, P)[k, j], j, k)
