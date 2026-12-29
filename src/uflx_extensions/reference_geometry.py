# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

"""Physical cell operations on fields given in reference coordinates.

The coordinate field x is an ordinary function on the reference cell.
Its Jacobian is assumed to have full column rank throughout the cell.
"""

from uflx import nodes
from uflx._src.extension import derived_indices
from uflx.arithmetic import square_root
from uflx.calculus import divergence, gradient, integral
from uflx.tensors import component_tensor, determinant, index_sum, inverse, transpose


def _cell(x: nodes.AbstractExpression) -> nodes.AbstractReferenceCell:
    cell = x.domain

    if not isinstance(cell, nodes.AbstractReferenceCell):
        raise ValueError("Coordinates must be defined on a reference cell.")

    if x.scalar_type != "real" or x.argument_spaces != () or x.free_indices != ():
        raise ValueError("Expected a real coordinate field without open slots or indices.")

    match x.value_shape:
        case (int(n),) if n >= cell.dimension:
            return cell
        case _:
            raise ValueError("Expected a coordinate vector of at least the cell dimension.")


def piola_scale(J: nodes.AbstractExpression) -> nodes.AbstractExpression:
    """Signed determinant for square maps, positive density for immersions."""
    n, k = J.value_shape

    if n == k:
        return determinant(J)

    return square_root(determinant(transpose(J) @ J))


def grad(u: nodes.AbstractExpression, x: nodes.AbstractExpression) -> nodes.AbstractExpression:
    """Transform the derivative axis, tangentially on embedded cells."""
    derivative = gradient(u, _cell(x))
    K = inverse(gradient(x))

    if len(u.value_shape) <= 1:
        return derivative @ K

    *axes, i, j = derived_indices("physical_gradient", (u, x), len(u.value_shape) + 2)
    return component_tensor(index_sum(derivative[*axes, i] * K[i, j], i), *axes, j)


def _flux_cell(
    q: nodes.AbstractExpression, x: nodes.AbstractExpression
) -> nodes.AbstractReferenceCell:
    cell = _cell(x)

    if q.domain != cell or q.value_shape != (cell.dimension,):
        raise ValueError("Expected an intrinsic vector field on the coordinate field's cell.")

    return cell


def flux(q: nodes.AbstractExpression, x: nodes.AbstractExpression) -> nodes.AbstractExpression:
    """Physical components of the contravariant Piola transform of q."""
    cell = _flux_cell(q, x)
    J = gradient(x, cell)
    return (q @ transpose(J)) / piola_scale(J)


def div_flux(q: nodes.AbstractExpression, x: nodes.AbstractExpression) -> nodes.AbstractExpression:
    """Physical divergence of the Piola transform, via the commuting identity."""
    cell = _flux_cell(q, x)
    return divergence(q, cell) / piola_scale(gradient(x))


def integrate(
    f: nodes.AbstractExpression,
    x: nodes.AbstractExpression,
    *,
    density: nodes.AbstractExpression | None = None,
) -> nodes.AbstractExpression:
    """Integrate physical values expressed in reference coordinates.

    Supply the positive measure density when it is already available, for
    example from transforming the parent cell's reference area vector.
    """
    cell = _cell(x)
    if density is None:
        J = gradient(x)
        n, k = J.value_shape
        density = abs(piola_scale(J)) if n == k else piola_scale(J)

    return integral(f * density, cell)


def conormal_density(
    x: nodes.AbstractExpression, normal: nodes.AbstractExpression
) -> tuple[nodes.AbstractExpression, nodes.AbstractExpression]:
    """Transform a reference area vector to a unit conormal and a positive density."""
    cell = _cell(x)
    if normal.value_shape != (cell.dimension,):
        raise ValueError("Expected a reference area vector")

    J = gradient(x)
    direction = normal @ inverse(J)
    length = square_root(direction @ direction)
    return direction / length, abs(piola_scale(J)) * length
