# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

"""Convert between real numerical arrays and UFLx literals."""

import numpy as np
from numpy.typing import ArrayLike

from uflx.nodes import AbstractExpression, Float, Integer, ScalarType, Tensor, Zero
from uflx.tensors import tensor


def table(values):
    """Convert a real numerical array into a UFLx literal."""
    values = np.asarray(values)
    if values.ndim == 0:
        return Float(float(values))
    if 0 in values.shape:
        return Zero(values.shape, (), (), ScalarType.real)
    return tensor(tuple(table(row) for row in values))


def as_real_array(data: AbstractExpression | ArrayLike) -> AbstractExpression:
    """Convert real numeric data to a UFLx literal array.

    A real UFLx expression is returned unchanged if it has no domain,
    argument spaces, or free indices.
    """
    if isinstance(data, AbstractExpression):
        if (
            data.domain is not None
            or data.argument_spaces
            or data.free_indices
            or data.scalar_type != ScalarType.real
        ):
            raise ValueError("operands must be domain-independent real arrays")
        return data
    array = np.asarray(data)
    if np.iscomplexobj(array):
        raise ValueError("operands must be real arrays")
    return table(array)


def literal_values(node: AbstractExpression):
    """Read the numerical values of a real UFLx literal array."""
    match node:
        case Float(x) | Integer(x):
            return x
        case Tensor(entries):
            return tuple(map(literal_values, entries))
        case Zero() if (
            not node.free_indices
            and not node.argument_spaces
            and all(isinstance(n, int) for n in node.value_shape)
        ):
            return np.zeros(node.value_shape)
    raise ValueError("expected a literal array")
