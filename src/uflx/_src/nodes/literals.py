# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Literal, cast, final

from typing_extensions import override

from . import scalar_types
from .arguments import argument_leaves
from .base import operand
from .expressions import AbstractExpression

if TYPE_CHECKING:
    from .. import types
    from .indices import AbstractExtent, Index
    from .spaces import AbstractSpace


@final
class Boolean(AbstractExpression):
    identifier = "uflx.Boolean"
    is_pointwise, domain = False, None
    value_shape, scalar_type = (), cast('Literal["boolean"]', "boolean")

    value: bool

    @override
    def _validate(self) -> None:
        if type(self.value) is not bool:
            raise TypeError(f"Boolean takes a bool, not {self.value!r}")


@final
class Integer(AbstractExpression):
    identifier = "uflx.Integer"
    is_pointwise, domain = False, None
    value_shape, scalar_type = (), cast('Literal["real"]', "real")

    value: int

    @override
    def _validate(self) -> None:
        if type(self.value) is not int:
            raise TypeError(f"Integer takes an int, not {self.value!r}")


@final
class Float(AbstractExpression):
    identifier = "uflx.Float"
    is_pointwise, domain = False, None
    value_shape, scalar_type = (), cast('Literal["real"]', "real")

    value: float

    @override
    def _validate(self) -> None:
        if type(self.value) is not float:
            raise TypeError(f"Float takes a float, not {self.value!r}")

        if not math.isfinite(self.value):
            raise ValueError(f"Float takes a finite float, not {self.value!r}")


@final
class Complex(AbstractExpression):
    identifier = "uflx.Complex"
    is_pointwise, domain = False, None
    value_shape, scalar_type = (), cast('Literal["complex"]', "complex")

    real: Integer | Float
    imag: Integer | Float


@final
class Zero(AbstractExpression):
    identifier = "uflx.Zero"
    is_pointwise, domain = False, None

    # The fields are the static type.
    _value_shape: tuple[int | AbstractExtent, ...]
    _free_indices: tuple[tuple[Index, int | AbstractExtent], ...] = operand()
    _argument_spaces: tuple[types.Argument[AbstractSpace], ...]
    _scalar_type: scalar_types.NumericalScalarType

    def expand_application(self, arguments: tuple[types.Argument[AbstractExpression], ...]) -> Zero:
        from ..algorithms.completion import zero_like

        return zero_like(self, (), *argument_leaves(arguments))

    @property
    def value_shape(self) -> tuple[int | AbstractExtent, ...]:
        return self._value_shape

    @property
    @override
    def free_indices(self) -> tuple[tuple[Index, int | AbstractExtent], ...]:
        return self._free_indices

    @property
    @override
    def argument_spaces(self) -> tuple[types.Argument[AbstractSpace], ...]:
        return self._argument_spaces

    @property
    def scalar_type(self) -> scalar_types.NumericalScalarType:
        return self._scalar_type

    @override
    def _validate(self) -> None:
        if cast("object", self.scalar_type) == "boolean":
            raise ValueError("Boolean zero is undefined")

        if type(self.scalar_type) is not str or self.scalar_type not in (
            "real",
            "complex",
        ):
            raise TypeError("Zero takes a real or complex scalar type")

        from .validation import extent, product_scalar_type

        for size in self.value_shape:
            extent(size)

        seen: set[Index] = set()
        for i, size in self.free_indices:
            extent(size)
            if i in seen:
                raise ValueError("free index is repeated")

            seen.add(i)

        for space in self.argument_spaces:
            _ = product_scalar_type(space)
