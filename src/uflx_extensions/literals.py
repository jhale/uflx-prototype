# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

"""Convert between real numerical arrays and UFLx literals."""

from typing import TypeAlias

import numpy as np
from numpy import asarray, zeros
from numpy.typing import ArrayLike, NDArray

from uflx import nodes, types
from uflx.tensors import tensor

LiteralValues: TypeAlias = float | int | tuple["LiteralValues", ...] | NDArray[np.float64]


def table(values: ArrayLike) -> nodes.AbstractExpression:
    """Convert a real numerical array into a UFLx literal."""
    array = asarray(values)
    if array.ndim == 0:
        return nodes.Float(float(array))
    if 0 in array.shape:
        return nodes.Zero(array.shape, (), (), types.ScalarType.real)
    return tensor(tuple(table(array[i, ...]) for i in range(len(array))))


def as_real_array(data: nodes.AbstractExpression | ArrayLike) -> nodes.AbstractExpression:
    """Convert real numeric data to a UFLx literal array.

    A real UFLx expression is returned unchanged if it has no domain,
    argument spaces, or free indices.
    """
    if isinstance(data, nodes.AbstractExpression):
        if (
            data.domain is not None
            or data.argument_spaces != ()
            or data.free_indices != ()
            or data.scalar_type != types.ScalarType.real
        ):
            raise ValueError("operands must be domain-independent real arrays")
        return data
    array = asarray(data)
    if np.iscomplexobj(array):
        raise ValueError("operands must be real arrays")
    return table(array)


def literal_values(node: nodes.AbstractExpression) -> LiteralValues:
    """Read the numerical values of a real UFLx literal array."""
    match node:
        case nodes.Float(x) | nodes.Integer(x):
            return x
        case nodes.Tensor(entries):
            return tuple(map(literal_values, entries))
        case nodes.Zero() if node.free_indices == () and node.argument_spaces == ():
            shape = tuple(n for n in node.value_shape if isinstance(n, int))
            if len(shape) == len(node.value_shape):
                return zeros(shape)
        case _:
            pass
    raise ValueError("expected a literal array")
