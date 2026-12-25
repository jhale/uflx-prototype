# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from itertools import product

from . import nodes
from .maps import Subentity
from .nodes.domains import coordinate_shape
from .tensors import determinant, gram, indexed, tensor


def jacobian(map: nodes.DomainMap | nodes.CellMap | Subentity) -> nodes.Gradient:
    if isinstance(map, Subentity):
        map = map.chart
    source = map.source
    if not (isinstance(source, tuple) or nodes.is_coordinate_domain(source)):
        raise TypeError("geometry requires a coordinate parameter domain")
    return nodes.Gradient(map.parameterisation, source)


def density(map: nodes.DomainMap | nodes.CellMap | Subentity) -> nodes.AbstractExpression:
    if isinstance(map, Subentity):
        map = map.chart
    J = jacobian(map)
    matrix: nodes.AbstractExpression
    source = coordinate_shape(map.source)
    target = coordinate_shape(map.target)
    if len(source) != 1 or len(target) != 1:
        # Keep the Jacobian tensorial. Only the volume calculation needs a matrix.
        if 0 in source or 0 in target:
            return nodes.Integer(int(0 in source))
        rows = product(*(range(n) for n in target))
        columns = tuple(product(*(range(n) for n in source)))
        matrix = tensor(
            tuple(tensor(tuple(indexed(J, *row, *col) for col in columns)) for row in rows)
        )
    else:
        matrix = J
    if matrix.value_shape[0] == matrix.value_shape[1]:
        return abs(determinant(matrix))
    return nodes.SquareRoot(determinant(gram(matrix)))


def physical_conormal(
    cell: nodes.CellMap, inclusion: nodes.DomainMap, reference: nodes.AbstractExpression
) -> nodes.AbstractExpression:
    from .arithmetic import square_root
    from .tensors import inverse, transpose

    inverse_jacobian = nodes.PullBack(inverse(jacobian(cell)), inclusion)
    normal = transpose(inverse_jacobian) @ reference
    return normal / square_root(normal @ normal)
