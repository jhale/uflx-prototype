# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from typing import TYPE_CHECKING

from .nodes import AbstractCoordinateDomain, CellMap, EuclideanSpace, Gradient, SquareRoot
from .tensors import determinant, matrix_product, transpose

if TYPE_CHECKING:
    from .nodes.expressions import AbstractExpression
    from .nodes.maps import DomainMap


def euclidean_space(dimension: int) -> EuclideanSpace:
    """Return the Euclidean coordinate domain of the given dimension."""
    return EuclideanSpace(dimension)


def jacobian(map: DomainMap | CellMap) -> Gradient:
    source = map.reference_cell if isinstance(map, CellMap) else map.parameter_domain
    if not isinstance(source, AbstractCoordinateDomain):
        raise TypeError("geometry requires a coordinate parameter domain")
    return Gradient(map.parameterisation, source)


def _metric(D: DomainMap | CellMap) -> AbstractExpression:
    # JᵀJ, the metric that the parameterisation induces on its parameter domain.
    J = jacobian(D)
    return matrix_product(transpose(J), J)


def density(map: DomainMap | CellMap) -> AbstractExpression:
    J = jacobian(map)
    if J.value_shape[0] == J.value_shape[1]:
        return abs(determinant(J))
    return SquareRoot(determinant(_metric(map)))
