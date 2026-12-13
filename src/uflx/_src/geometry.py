# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from . import nodes, types
from .tensors import determinant, matrix_product, transpose


def euclidean_space(
    shape: tuple[int, ...] = (), *, scalar_type: types.NumericalScalarType = types.ScalarType.real
) -> nodes.EuclideanSpace:
    """Return the Euclidean space of real or complex values with the given shape.

    The default ``()`` gives scalars, ``(d,)`` gives vectors and ``(m, n)`` gives
    matrices. A real space also serves as a coordinate domain with a coordinate
    vector with one entry per scalar component. The point domain has shape ``(0,)``.
    """
    return nodes.EuclideanSpace(shape, scalar_type)


def jacobian(map: nodes.DomainMap | nodes.CellMap) -> nodes.Gradient:
    source = map.source
    if not isinstance(source, (nodes.AbstractCoordinateDomain, tuple)):
        raise TypeError("geometry requires a coordinate parameter domain")
    return nodes.Gradient(map.parameterisation, source)


def _metric(D: nodes.DomainMap | nodes.CellMap) -> nodes.AbstractExpression:
    # JᵀJ, the metric that the parameterisation induces on its parameter domain.
    J = jacobian(D)
    return matrix_product(transpose(J), J)


def density(map: nodes.DomainMap | nodes.CellMap) -> nodes.AbstractExpression:
    J = jacobian(map)
    if J.value_shape[0] == J.value_shape[1]:
        return abs(determinant(J))
    return nodes.SquareRoot(determinant(_metric(map)))
