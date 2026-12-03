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

from uflx.nodes import (
    AbstractExpression,
    AbstractExtent,
    AbstractIndexTable,
    ScalarType,
)
from uflx.typing import Construction, ExpressionScalarType, Extent

__all__ = ["RuntimeArray", "RuntimeExtent", "runtime_array", "runtime_extent"]


_SCALAR_TYPES = (
    np.bool_,
    np.int8,
    np.int16,
    np.int32,
    np.int64,
    np.uint8,
    np.uint16,
    np.uint32,
    np.uint64,
    np.float16,
    np.float32,
    np.float64,
    np.complex64,
    np.complex128,
)


def _dtype(spec: np.dtype | type[np.generic]) -> np.dtype:
    if isinstance(spec, np.dtype):
        if spec.isnative and spec.metadata is None and spec.type in _SCALAR_TYPES:
            return spec
    elif isinstance(spec, type) and spec in _SCALAR_TYPES:
        return np.dtype(spec)
    raise TypeError(f"expected a native fixed-width NumPy scalar type or dtype, got {spec!r}")


def _scalar_type(dt: np.dtype) -> ExpressionScalarType:
    if dt.kind == "b":
        return ScalarType.boolean
    if dt.kind == "c":
        return ScalarType.complex
    return ScalarType.real


@final
class RuntimeExtent(AbstractExtent):
    """A named axis length that can be shared by several array inputs."""

    identifier = "uflx_extensions.RuntimeExtent"
    value_fields = index_fields = labels = binding_fields = scope = ()
    label: str


class RuntimeArray(AbstractExpression):
    """A domain-independent typed array with fixed or runtime axis lengths."""

    identifier = "uflx_extensions.RuntimeArray"
    is_terminal = True
    is_pointwise = False
    requires_matching_domains = False
    value_fields = index_fields = labels = binding_fields = scope = commuting = ()
    label: str | tuple[Construction, ...]
    _value_shape: tuple[Extent, ...]

    dtype_name: str

    @property
    @override
    def dtype(self) -> np.dtype:
        return np.dtype(self.dtype_name)

    @property
    def value_shape(self) -> tuple[Extent, ...]:
        return self._value_shape

    @property
    def scalar_type(self) -> ExpressionScalarType:
        return _scalar_type(self.dtype)

    @property
    def domain(self) -> None:
        return None

    @property
    def free_indices(self) -> tuple[()]:
        return ()

    @property
    def argument_spaces(self) -> tuple[()]:
        return ()

    @override
    def _validate(self) -> None:
        if _dtype(np.dtype(self.dtype_name)).name != self.dtype_name:
            raise TypeError("runtime array nodes require a canonical dtype name")
        if (self.dtype.kind in "iu") != isinstance(self, AbstractIndexTable):
            raise TypeError("use runtime_array to declare an integer input")
        for n in self.value_shape:
            if isinstance(n, AbstractExtent):
                continue
            if type(n) is not int:
                raise TypeError("expected an integer or an abstract extent")
            if n < 0:
                raise ValueError("array extents must be nonnegative")


def runtime_extent(label: str) -> RuntimeExtent:
    """Declare a named axis length shared by runtime arrays."""
    return RuntimeExtent(label)


@final
class _IntegerRuntimeArray(RuntimeArray, AbstractIndexTable):
    """Integer inputs may also supply the entries of a GatheredIndex."""

    identifier = "uflx_extensions.IntegerRuntimeArray"
    value_fields = index_fields = labels = binding_fields = scope = commuting = ()
    is_terminal = True
    is_pointwise = False
    requires_matching_domains = False

    @property
    def shape(self) -> tuple[Extent, ...]:
        return self.value_shape

    @property
    def extent(self) -> None:
        return None


def runtime_array(
    label: str | tuple[Construction, ...],
    shape: Sequence[Extent],
    *,
    dtype: np.dtype | type[np.generic],
) -> RuntimeArray:
    """Declare the exact native scalar dtype and axis lengths of a kernel input."""
    dt = _dtype(dtype)
    cls = _IntegerRuntimeArray if dt.kind in "iu" else RuntimeArray
    return cls(label, tuple(shape), dt.name)
