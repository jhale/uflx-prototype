# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from abc import ABC
from collections.abc import Callable
from typing import TYPE_CHECKING, Literal, cast, final

from typing_extensions import override

from . import scalar_types
from .base import value
from .caching import cached
from .expressions import AbstractExpression, Pointwise
from .literals import Complex, Float, Integer, Zero
from .scalar_types import common_scalar_type, numerical_type

if TYPE_CHECKING:
    from .. import types
    from .indices import AbstractExtent
    from .spaces import AbstractSpace


@final
class Sum(Pointwise):
    identifier = "uflx.Sum"

    first: AbstractExpression = value()
    second: AbstractExpression = value()
    linear_in = ((first, second),)

    @property
    @cached
    def value_shape(self) -> tuple[int | AbstractExtent, ...]:
        return self.first.value_shape

    @property
    @cached
    def scalar_type(self) -> scalar_types.NumericalScalarType:
        return numerical_type(common_scalar_type(self.first, self.second))

    @override
    def _validate(self) -> None:
        if self.first.value_shape != self.second.value_shape:
            raise ValueError("sum value shapes differ")


@final
class Product(Pointwise):
    identifier = "uflx.Product"

    first: AbstractExpression = value()
    second: AbstractExpression = value()
    linear_in = ((first,), (second,))

    @property
    @cached
    def value_shape(self) -> tuple[int | AbstractExtent, ...]:
        first_shape = self.first.value_shape
        return self.second.value_shape if first_shape == () else first_shape

    @property
    @cached
    def scalar_type(self) -> scalar_types.NumericalScalarType:
        return numerical_type(common_scalar_type(self.first, self.second))

    @override
    def _validate(self) -> None:
        if self.first.value_shape != () and self.second.value_shape != ():
            raise ValueError("product requires at least one scalar operand")


@final
class Division(Pointwise):
    identifier = "uflx.Division"

    numerator: AbstractExpression = value()
    denominator: AbstractExpression = value()
    linear_in = ((numerator,),)

    def forward_derivative(
        self,
        at: Callable[[AbstractExpression], AbstractExpression],
        derivative: Callable[[AbstractExpression], AbstractExpression],
        depends: Callable[[AbstractExpression], bool],
    ) -> AbstractExpression:
        c = at(self.denominator)
        db = derivative(self.numerator)
        if not depends(self.denominator):
            return db / c

        quotient = at(self.numerator) / c
        return (db - quotient * derivative(self.denominator)) / c

    @property
    @cached
    def value_shape(self) -> tuple[int | AbstractExtent, ...]:
        return self.numerator.value_shape

    @property
    @cached
    def scalar_type(self) -> scalar_types.NumericalScalarType:
        return numerical_type(common_scalar_type(self.numerator, self.denominator))

    @override
    def _validate(self) -> None:
        if self.denominator.value_shape != ():
            raise ValueError("division requires a scalar denominator")

        if self.denominator.argument_spaces != ():
            raise ValueError("nonlinear operand has argument spaces")


@final
class Power(Pointwise):
    identifier = "uflx.Power"

    base: AbstractExpression = value()
    exponent: AbstractExpression = value()

    @property
    def value_shape(self) -> tuple[()]:
        return ()

    def forward_derivative(
        self,
        at: Callable[[AbstractExpression], AbstractExpression],
        derivative: Callable[[AbstractExpression], AbstractExpression],
        depends: Callable[[AbstractExpression], bool],
    ) -> AbstractExpression:
        from ..algorithms.completion import zero_like
        from ..arithmetic import logarithm, power
        from ..literals import complex_literal, num

        # Match the original exponent before substituting the differentiation point.
        literal = self.exponent

        if isinstance(literal, Complex) and literal.imag.value == 0:
            literal = literal.real

        if isinstance(literal, Zero) or (
            isinstance(literal, (Integer, Float)) and literal.value == 0
        ):
            return zero_like(self, self.argument_spaces)

        if isinstance(literal, (Integer, Float)) and literal.value == 1:
            return derivative(self.base)

        base, exponent = at(self.base), at(self.exponent)
        db = derivative(self.base)

        if not depends(self.exponent):
            # Keep literal exponents literal so repeated derivatives reach the unit rule.
            if isinstance(literal, (Integer, Float)):
                real = num(literal.value - 1)
                reduced = (
                    complex_literal(real, exponent.imag) if isinstance(exponent, Complex) else real
                )
            else:
                reduced = exponent + num(-1)

            return exponent * power(base, reduced) * db

        # Power casts a real base to complex with imaginary part +0 on the cut.
        log_base = base

        if base.scalar_type == "real" and exponent.scalar_type == "complex":
            log_base = base + complex_literal(num(0), num(0))

        return power(base, exponent) * (
            logarithm(log_base) * derivative(self.exponent) + (exponent * db) / base
        )

    @property
    @cached
    def scalar_type(self) -> scalar_types.NumericalScalarType:
        return numerical_type(common_scalar_type(self.base, self.exponent))

    @override
    def _validate(self) -> None:
        if self.base.value_shape != () or self.exponent.value_shape != ():
            raise ValueError("power requires scalar operands")

        if self.exponent.argument_spaces != ():
            raise ValueError("nonlinear operand has argument spaces")

        if self.base.argument_spaces != ():
            raise ValueError("power base has argument spaces")


@final
class Conjugate(Pointwise):
    identifier = "uflx.Conjugate"
    operand: AbstractExpression = value()
    linear_in = ((operand,),)

    def expand_application(
        self, arguments: tuple[types.Argument[AbstractExpression], ...]
    ) -> Conjugate:
        from ..algorithms.completion import promote
        from ..arithmetic import conjugate
        from ..forms import partial

        def conjugate_argument(
            space: types.Argument[AbstractSpace], value: types.Argument[AbstractExpression]
        ) -> types.Argument[AbstractExpression]:
            if isinstance(space, tuple) and isinstance(value, tuple):
                return tuple(conjugate_argument(s, v) for s, v in zip(space, value, strict=True))

            if isinstance(space, tuple) or isinstance(value, tuple):
                raise ValueError("argument grouping differs: tuple structure does not match")

            return conjugate(promote(space, value))

        arguments = tuple(
            conjugate_argument(space, value)
            for space, value in zip(self.argument_spaces, arguments, strict=True)
        )

        return conjugate(partial(self.operand, *arguments))

    @property
    @cached
    def value_shape(self) -> tuple[int | AbstractExtent, ...]:
        return self.operand.value_shape

    @property
    @override
    @cached
    def argument_spaces(self) -> tuple[types.Argument[AbstractSpace], ...]:
        # The free functions import the nodes, so the import is local.
        from ..spaces import conjugated

        return tuple(conjugated(V) for V in self.operand.argument_spaces)

    @property
    @cached
    def scalar_type(self) -> scalar_types.NumericalScalarType:
        return numerical_type(self.operand.scalar_type)


class _ScalarFunction(Pointwise, ABC):
    operand: AbstractExpression = value()

    @property
    def value_shape(self) -> tuple[()]:
        return ()

    @override
    def _validate(self) -> None:
        _ = numerical_type(self.operand.scalar_type)
        if self.operand.value_shape != ():
            raise ValueError("operation requires a scalar")

        if self.operand.argument_spaces != ():
            raise ValueError("nonlinear operand has argument spaces")


@final
class RealPart(_ScalarFunction):
    identifier = "uflx.RealPart"
    scalar_type = cast('Literal["real"]', "real")
    linear_in = (_ScalarFunction.value_fields,)


@final
class ImaginaryPart(_ScalarFunction):
    identifier = "uflx.ImaginaryPart"
    scalar_type = cast('Literal["real"]', "real")
    linear_in = (_ScalarFunction.value_fields,)


@final
class Absolute(_ScalarFunction):
    identifier = "uflx.Absolute"
    scalar_type = cast('Literal["real"]', "real")

    def forward_derivative(
        self,
        at: Callable[[AbstractExpression], AbstractExpression],
        derivative: Callable[[AbstractExpression], AbstractExpression],
        _depends: Callable[[AbstractExpression], bool],
    ) -> AbstractExpression:
        from ..arithmetic import absolute, conjugate, real_part

        value = at(self.operand)
        return real_part((conjugate(value) / absolute(value)) * derivative(self.operand))


@final
class SquareRoot(_ScalarFunction):
    identifier = "uflx.SquareRoot"

    def forward_derivative(
        self,
        at: Callable[[AbstractExpression], AbstractExpression],
        derivative: Callable[[AbstractExpression], AbstractExpression],
        _depends: Callable[[AbstractExpression], bool],
    ) -> AbstractExpression:
        from ..arithmetic import square_root
        from ..literals import num

        return derivative(self.operand) / (num(2) * square_root(at(self.operand)))

    @property
    @cached
    def scalar_type(self) -> scalar_types.NumericalScalarType:
        return numerical_type(self.operand.scalar_type)


@final
class Logarithm(_ScalarFunction):
    identifier = "uflx.Logarithm"

    def forward_derivative(
        self,
        at: Callable[[AbstractExpression], AbstractExpression],
        derivative: Callable[[AbstractExpression], AbstractExpression],
        _depends: Callable[[AbstractExpression], bool],
    ) -> AbstractExpression:
        return derivative(self.operand) / at(self.operand)

    @property
    @cached
    def scalar_type(self) -> scalar_types.NumericalScalarType:
        return numerical_type(self.operand.scalar_type)
