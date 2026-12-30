# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

"""Convert between real numerical arrays and UFLx literals."""

from math import prod
from typing import Literal, TypeAlias, cast, final

import numpy as np
from numpy import asarray, frombuffer, iscomplexobj, isfinite, zeros
from numpy.typing import ArrayLike, NDArray
from typing_extensions import override

from uflx import extension, nodes
from uflx.arithmetic import num, zero
from uflx.tensors import tensor

LiteralValues: TypeAlias = float | int | tuple["LiteralValues", ...] | NDArray[np.float64]


@final
class ArrayLiteral(extension.AbstractExpression):
    """A dense real constant stored as one immutable UFLx terminal."""

    identifier = "uflx_extensions.ArrayLiteral"
    is_pointwise = False
    scalar_type = cast('Literal["real"]', "real")
    _value_shape: tuple[int, ...]
    data: bytes | str

    @property
    def domain(self) -> None:
        return None

    @property
    def value_shape(self) -> tuple[int, ...]:
        return self._value_shape

    @property
    def values(self) -> NDArray[np.float64]:
        """Read a fresh view backed by immutable bytes."""
        # Older pickles contain a hexadecimal string.
        buffer = bytes.fromhex(self.data) if isinstance(self.data, str) else self.data
        return frombuffer(buffer, dtype="<f8").reshape(self.value_shape)

    @override
    def _validate(self) -> None:
        if any(type(n) is not int or n < 0 for n in self.value_shape):
            raise ValueError("expected nonnegative integer array extents")

        size = 8 * prod(self.value_shape)
        if isinstance(self.data, str):
            if len(self.data) != 2 * size or self.data != self.data.lower():
                raise ValueError("expected a canonical hexadecimal float64 payload")
        elif not isinstance(self.data, bytes) or len(self.data) != size:
            raise ValueError("expected a canonical float64 payload matching the shape")

        if not bool(isfinite(self.values).all()):
            raise ValueError("array entries must be finite")


def array(values: ArrayLike) -> ArrayLiteral:
    """Snapshot a real array in row-major order, independently of source layout."""
    data = asarray(values)
    if iscomplexobj(data):
        raise ValueError("expected a real array")

    # Fix byte order for portable identity.
    return ArrayLiteral(data.shape, asarray(data, dtype="<f8").tobytes())


def table(values: ArrayLike) -> nodes.AbstractExpression:
    """Build a tensor of literals, preserving integers for exact contractions."""
    array = asarray(values)
    if array.ndim == 0:
        if array.dtype.kind in "iu":
            return num(int(array))

        return num(float(array))

    if 0 in array.shape:
        return zero(array.shape, (), (), "real")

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
            or data.scalar_type != "real"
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
        case ArrayLiteral():
            return node.values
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
