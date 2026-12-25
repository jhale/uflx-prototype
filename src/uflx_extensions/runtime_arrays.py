# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Typed arrays supplied at evaluation time."""

from collections.abc import Sequence
from typing import final

import numpy as np
from typing_extensions import override

from uflx import nodes, types
from uflx.nodes import label
from uflx.types import Construction

__all__ = [
    "ArraySpace",
    "RuntimeArray",
    "RuntimeExtent",
    "array_space",
    "runtime_array",
    "runtime_extent",
]


def _dtype(spec: np.dtype | type[np.generic]) -> np.dtype:
    if isinstance(spec, type) and issubclass(spec, np.generic):
        dt = np.dtype(spec)
        if dt.type is spec:
            spec = dt
    if isinstance(spec, np.dtype) and spec.isnative and spec.metadata is None:
        if nodes.dtype_kind(spec) in "biufc":
            return spec
    raise TypeError(f"expected a native fixed-width NumPy scalar type or dtype, got {spec!r}")


def _scalar_type(dt: np.dtype) -> types.ExpressionScalarType:
    if dt.kind == "b":
        return types.ScalarType.boolean
    if nodes.dtype_kind(dt) == "c":
        return types.ScalarType.complex
    return types.ScalarType.real


@final
class RuntimeExtent(nodes.AbstractExtent, nodes.AbstractExpression):
    """A named axis length that can be shared by several array inputs."""

    identifier = "uflx_extensions.RuntimeExtent"
    is_terminal = True
    is_pointwise = False
    requires_matching_domains = False
    scalar_type = types.ScalarType.real
    label: str

    @property
    def domain(self) -> None:
        return None

    @property
    def value_shape(self) -> tuple[()]:
        return ()


def _check_shape(shape: tuple[types.Extent, ...]) -> None:
    for n in shape:
        if isinstance(n, nodes.AbstractExtent):
            continue
        if type(n) is not int:
            raise TypeError("expected an integer or an abstract extent")
        if n < 0:
            raise ValueError("array extents must be nonnegative")


@final
class ArraySpace(nodes.AbstractFunctionSpace):
    """Real array arguments whose dimensions may be supplied at runtime."""

    identifier = "uflx_extensions.ArraySpace"
    domain, argument_spaces = None, ()
    scalar_type = types.ScalarType.real
    shape: tuple[types.Extent, ...]

    @property
    def value_shape(self) -> tuple[types.Extent, ...]:
        return self.shape

    @override
    def _validate(self) -> None:
        _check_shape(self.shape)


def array_space(shape: Sequence[types.Extent]) -> ArraySpace:
    """Declare the shape of an array-valued form argument."""
    return ArraySpace(tuple(shape))


class RuntimeArray(nodes.AbstractExpression):
    """A domain-independent typed array with fixed or runtime axis lengths."""

    identifier = "uflx_extensions.RuntimeArray"
    is_terminal = True
    is_pointwise = False
    requires_matching_domains = False
    label: str | tuple[Construction, ...] = label()
    _value_shape: tuple[types.Extent, ...]

    dtype_name: str

    @property
    @override
    def dtype(self) -> np.dtype:
        return np.dtype(self.dtype_name)

    @property
    def value_shape(self) -> tuple[types.Extent, ...]:
        return self._value_shape

    @property
    def scalar_type(self) -> types.ExpressionScalarType:
        return _scalar_type(self.dtype)

    @property
    def domain(self) -> None:
        return None

    @override
    def _validate(self) -> None:
        if _dtype(np.dtype(self.dtype_name)).name != self.dtype_name:
            raise TypeError("runtime array nodes require a canonical dtype name")
        _check_shape(self.value_shape)


def runtime_extent(label: str) -> RuntimeExtent:
    """Declare a named axis length shared by runtime arrays."""
    return RuntimeExtent(label)


def runtime_array(
    label: str | tuple[Construction, ...],
    shape: Sequence[types.Extent],
    *,
    dtype: np.dtype | type[np.generic],
) -> RuntimeArray:
    """Declare a kernel input with a native NumPy or ml_dtypes numeric or boolean dtype."""
    dt = _dtype(dtype)
    return RuntimeArray(label, tuple(shape), dt.name)
