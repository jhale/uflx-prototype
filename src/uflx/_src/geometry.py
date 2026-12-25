# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from . import nodes
from .tensors import determinant, gram


def euclidean_space(dimension: int) -> nodes.EuclideanSpace:
    """Return real coordinate space of the given dimension, including zero for a point."""
    return nodes.EuclideanSpace(dimension)


def jacobian(map: nodes.DomainMap | nodes.CellMap) -> nodes.Gradient:
    source = map.source
    if not isinstance(source, (nodes.AbstractCoordinateDomain, tuple)):
        raise TypeError("geometry requires a coordinate parameter domain")
    return nodes.Gradient(map.parameterisation, source)


def density(map: nodes.DomainMap | nodes.CellMap) -> nodes.AbstractExpression:
    J = jacobian(map)
    if J.value_shape[0] == J.value_shape[1]:
        return abs(determinant(J))
    return nodes.SquareRoot(determinant(gram(J)))
