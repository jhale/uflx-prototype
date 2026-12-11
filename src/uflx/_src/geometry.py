# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from typing import TYPE_CHECKING

from .nodes import (
    AbstractCoordinateDomain,
    CellMap,
    EuclideanSpace,
    Gradient,
    ScalarType,
    SquareRoot,
)
from .tensors import determinant, matrix_product, transpose

if TYPE_CHECKING:
    from .nodes.expressions import AbstractExpression
    from .nodes.maps import DomainMap
    from .typing import NumericalScalarType


def euclidean_space(
    shape: tuple[int, ...] = (), *, scalar_type: NumericalScalarType = ScalarType.real
) -> EuclideanSpace:
    """Return the Euclidean space of real or complex values with the given shape.

    The default ``()`` gives scalars, ``(d,)`` gives vectors and ``(m, n)`` gives
    matrices. A real space also serves as a coordinate domain with a coordinate
    vector with one entry per scalar component. The point domain has shape ``(0,)``.
    """
    return EuclideanSpace(shape, scalar_type)


def jacobian(map: DomainMap | CellMap) -> Gradient:
    source = map.reference_cell if isinstance(map, CellMap) else map.parameter_domain
    if not isinstance(source, (AbstractCoordinateDomain, tuple)):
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
