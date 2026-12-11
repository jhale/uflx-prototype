# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, final

from typing_extensions import override

from ..typing import Argument, NumericalScalarType
from .caching import cached
from .expressions import AbstractExpression
from .literals import Complex, Float, Integer, Zero
from .scalar_types import ScalarType, common_scalar_type, numerical_type
from .structure import common_operand_domain

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..typing.nodes import ArgumentSpaces, Transform
    from .domains import FieldDomain
    from .indices import AbstractExtent, Index
    from .spaces import AbstractFunctionSpace


@final
class Sum(AbstractExpression):
    identifier = "uflx.Sum"
    is_terminal = False
    is_pointwise = True
    requires_matching_domains = True
    value_fields = commuting = ("first", "second")
    index_fields = labels = binding_fields = scope = ()
    first: AbstractExpression
    second: AbstractExpression

    @property
    @cached
    def value_shape(self) -> tuple[int | AbstractExtent, ...]:
        return self.first.value_shape

    @property
    @cached
    def free_indices(self) -> tuple[tuple[Index, int | AbstractExtent], ...]:
        return tuple(dict(self.first.free_indices + self.second.free_indices).items())

    @property
    @cached
    def argument_spaces(self) -> ArgumentSpaces:
        return self.first.argument_spaces

    @property
    @cached
    def scalar_type(self) -> NumericalScalarType:
        return numerical_type(common_scalar_type(self.first, self.second))

    @property
    def domain(self) -> FieldDomain | None:
        return common_operand_domain(self)

    @override
    def _validate(self) -> None:
        if self.first.value_shape != self.second.value_shape:
            raise ValueError("sum value shapes differ")
        if self.first.argument_spaces != self.second.argument_spaces:
            raise ValueError("sum argument spaces differ")


@final
class Product(AbstractExpression):
    identifier = "uflx.Product"
    is_terminal = False
    is_pointwise = True
    requires_matching_domains = True
    value_fields = ("first", "second")
    index_fields = labels = binding_fields = scope = commuting = ()
    first: AbstractExpression
    second: AbstractExpression

    def forward_derivative(self, at: Transform, derivative: Transform) -> AbstractExpression:
        return derivative(self.first) * at(self.second) + at(self.first) * derivative(self.second)

    def expand_application(self, arguments: tuple[Argument[AbstractExpression], ...]) -> Product:
        from ..forms import apply

        split = len(self.first.argument_spaces)
        return apply(self.first, arguments[:split]) * apply(self.second, arguments[split:])

    @property
    @cached
    def argument_spaces(self) -> ArgumentSpaces:
        return self.first.argument_spaces + self.second.argument_spaces

    @property
    @cached
    def value_shape(self) -> tuple[int | AbstractExtent, ...]:
        first_shape = self.first.value_shape
        return self.second.value_shape if first_shape == () else first_shape

    @property
    @cached
    def free_indices(self) -> tuple[tuple[Index, int | AbstractExtent], ...]:
        return tuple(dict(self.first.free_indices + self.second.free_indices).items())

    @property
    @cached
    def scalar_type(self) -> NumericalScalarType:
        return numerical_type(common_scalar_type(self.first, self.second))

    @property
    def domain(self) -> FieldDomain | None:
        return common_operand_domain(self)

    @override
    def _validate(self) -> None:
        if self.first.value_shape != () and self.second.value_shape != ():
            raise ValueError("product requires at least one scalar operand")


@final
class Division(AbstractExpression):
    identifier = "uflx.Division"
    is_terminal = False
    is_pointwise = True
    requires_matching_domains = True
    value_fields = ("numerator", "denominator")
    commuting = ("numerator",)
    index_fields = labels = binding_fields = scope = ()
    numerator: AbstractExpression
    denominator: AbstractExpression

    def forward_derivative_with_dependencies(
        self,
        at: Transform,
        derivative: Transform,
        depends_on_variable: Callable[[AbstractExpression], bool],
    ) -> AbstractExpression:
        c = at(self.denominator)
        db = derivative(self.numerator)
        if not depends_on_variable(self.denominator):
            return db / c
        quotient = at(self.numerator) / c
        return (db - quotient * derivative(self.denominator)) / c

    @property
    @cached
    def value_shape(self) -> tuple[int | AbstractExtent, ...]:
        return self.numerator.value_shape

    @property
    @cached
    def free_indices(self) -> tuple[tuple[Index, int | AbstractExtent], ...]:
        return tuple(dict(self.numerator.free_indices + self.denominator.free_indices).items())

    @property
    @cached
    def argument_spaces(self) -> ArgumentSpaces:
        return self.numerator.argument_spaces

    @property
    @cached
    def scalar_type(self) -> NumericalScalarType:
        return numerical_type(common_scalar_type(self.numerator, self.denominator))

    @property
    def domain(self) -> FieldDomain | None:
        return common_operand_domain(self)

    @override
    def _validate(self) -> None:
        if self.denominator.value_shape != ():
            raise ValueError("division requires a scalar denominator")
        if self.denominator.argument_spaces != ():
            raise ValueError("nonlinear operand has argument spaces")


@final
class Power(AbstractExpression):
    identifier = "uflx.Power"
    is_terminal = False
    is_pointwise = True
    requires_matching_domains = True
    value_fields = ("base", "exponent")
    index_fields = labels = binding_fields = scope = commuting = ()
    base: AbstractExpression
    exponent: AbstractExpression

    def forward_derivative_with_dependencies(
        self,
        at: Transform,
        derivative: Transform,
        depends_on_variable: Callable[[AbstractExpression], bool],
    ) -> AbstractExpression:
        from ..algorithms.rewriting import zero_like

        # Match the original exponent before substituting the differentiation point.
        literal = self.exponent
        if isinstance(literal, Complex) and literal.imag.value == 0:
            literal = literal.real
        if (
            isinstance(literal, Zero)
            or literal is Integer(0)
            or literal is Float(0.0)
            or literal is Float(-0.0)
        ):
            return zero_like(self, self.argument_spaces)
        if literal is Integer(1) or literal is Float(1.0):
            return derivative(self.base)

        base, exponent = at(self.base), at(self.exponent)
        db = derivative(self.base)
        if not depends_on_variable(self.exponent):
            # Keep literal exponents literal so repeated derivatives reach the unit rule.
            if isinstance(literal, (Integer, Float)):
                real = (
                    Integer(literal.value - 1)
                    if isinstance(literal, Integer)
                    else Float(literal.value - 1)
                )
                reduced = Complex(real, exponent.imag) if isinstance(exponent, Complex) else real
            else:
                reduced = exponent + Integer(-1)
            return exponent * Power(base, reduced) * db
        # Power casts a real base to complex with imaginary part +0 on the cut.
        log_base = base
        if base.scalar_type == ScalarType.real and exponent.scalar_type == ScalarType.complex:
            log_base = base + Complex(Integer(0), Integer(0))
        return Power(base, exponent) * (
            Logarithm(log_base) * derivative(self.exponent) + (exponent * db) / base
        )

    @property
    @cached
    def value_shape(self) -> tuple[()]:
        return ()

    @property
    @cached
    def free_indices(self) -> tuple[tuple[Index, int | AbstractExtent], ...]:
        return tuple(dict(self.base.free_indices + self.exponent.free_indices).items())

    @property
    @cached
    def argument_spaces(self) -> tuple[()]:
        return ()

    @property
    @cached
    def scalar_type(self) -> NumericalScalarType:
        return numerical_type(common_scalar_type(self.base, self.exponent))

    @property
    def domain(self) -> FieldDomain | None:
        return common_operand_domain(self)

    @override
    def _validate(self) -> None:
        if self.base.value_shape != () or self.exponent.value_shape != ():
            raise ValueError("power requires scalar operands")
        if self.exponent.argument_spaces != ():
            raise ValueError("nonlinear operand has argument spaces")
        if self.base.argument_spaces != ():
            raise ValueError("power base has argument spaces")


@final
class Conjugate(AbstractExpression):
    identifier = "uflx.Conjugate"
    is_terminal = False
    is_pointwise = True
    requires_matching_domains = False
    value_fields = commuting = ("operand",)
    index_fields = labels = binding_fields = scope = ()
    operand: AbstractExpression

    def expand_application(self, arguments: tuple[Argument[AbstractExpression], ...]) -> Conjugate:
        from ..algorithms.rewriting import promote
        from ..forms import apply

        def conjugate_argument(
            space: Argument[AbstractFunctionSpace], value: Argument[AbstractExpression]
        ) -> Argument[AbstractExpression]:
            if isinstance(space, tuple) and isinstance(value, tuple):
                return tuple(conjugate_argument(s, v) for s, v in zip(space, value, strict=True))
            if isinstance(space, tuple) or isinstance(value, tuple):
                raise ValueError("argument grouping differs: tuple structure does not match")
            return Conjugate(promote(space, value))

        arguments = tuple(
            conjugate_argument(space, value)
            for space, value in zip(self.argument_spaces, arguments, strict=True)
        )
        return Conjugate(apply(self.operand, arguments))

    @property
    @cached
    def value_shape(self) -> tuple[int | AbstractExtent, ...]:
        return self.operand.value_shape

    @property
    @cached
    def free_indices(self) -> tuple[tuple[Index, int | AbstractExtent], ...]:
        return self.operand.free_indices

    @property
    @cached
    def argument_spaces(self) -> ArgumentSpaces:
        # The free functions import the nodes, so the import is local.
        from ..spaces import conjugated

        return tuple(conjugated(V) for V in self.operand.argument_spaces)

    @property
    @cached
    def scalar_type(self) -> NumericalScalarType:
        return numerical_type(self.operand.scalar_type)

    @property
    @cached
    def domain(self) -> FieldDomain | None:
        return self.operand.domain


@final
class RealPart(AbstractExpression):
    identifier = "uflx.RealPart"
    is_terminal = False
    is_pointwise = True
    requires_matching_domains = False
    value_fields = commuting = ("operand",)
    index_fields = labels = binding_fields = scope = ()
    operand: AbstractExpression

    @property
    @cached
    def value_shape(self) -> tuple[()]:
        return ()

    @property
    @cached
    def free_indices(self) -> tuple[tuple[Index, int | AbstractExtent], ...]:
        return self.operand.free_indices

    @property
    @cached
    def argument_spaces(self) -> tuple[()]:
        return ()

    @property
    @cached
    def scalar_type(self) -> Literal["real"]:
        return ScalarType.real

    @property
    @cached
    def domain(self) -> FieldDomain | None:
        return self.operand.domain

    @override
    def _validate(self) -> None:
        _scalar_operand(self.operand)


@final
class ImaginaryPart(AbstractExpression):
    identifier = "uflx.ImaginaryPart"
    is_terminal = False
    is_pointwise = True
    requires_matching_domains = False
    value_fields = commuting = ("operand",)
    index_fields = labels = binding_fields = scope = ()
    operand: AbstractExpression

    @property
    @cached
    def value_shape(self) -> tuple[()]:
        return ()

    @property
    @cached
    def free_indices(self) -> tuple[tuple[Index, int | AbstractExtent], ...]:
        return self.operand.free_indices

    @property
    @cached
    def argument_spaces(self) -> tuple[()]:
        return ()

    @property
    @cached
    def scalar_type(self) -> Literal["real"]:
        return ScalarType.real

    @property
    @cached
    def domain(self) -> FieldDomain | None:
        return self.operand.domain

    @override
    def _validate(self) -> None:
        _scalar_operand(self.operand)


@final
class Absolute(AbstractExpression):
    identifier = "uflx.Absolute"
    is_terminal = False
    is_pointwise = True
    requires_matching_domains = False
    value_fields = ("operand",)
    index_fields = labels = binding_fields = scope = commuting = ()
    operand: AbstractExpression

    def forward_derivative(self, at: Transform, derivative: Transform) -> AbstractExpression:
        value = at(self.operand)
        return RealPart((Conjugate(value) / Absolute(value)) * derivative(self.operand))

    @property
    @cached
    def value_shape(self) -> tuple[()]:
        return ()

    @property
    @cached
    def free_indices(self) -> tuple[tuple[Index, int | AbstractExtent], ...]:
        return self.operand.free_indices

    @property
    @cached
    def argument_spaces(self) -> tuple[()]:
        return ()

    @property
    @cached
    def scalar_type(self) -> Literal["real"]:
        return ScalarType.real

    @property
    @cached
    def domain(self) -> FieldDomain | None:
        return self.operand.domain

    @override
    def _validate(self) -> None:
        _scalar_operand(self.operand)


@final
class SquareRoot(AbstractExpression):
    identifier = "uflx.SquareRoot"
    is_terminal = False
    is_pointwise = True
    requires_matching_domains = False
    value_fields = ("operand",)
    index_fields = labels = binding_fields = scope = commuting = ()
    operand: AbstractExpression

    def forward_derivative(self, at: Transform, derivative: Transform) -> AbstractExpression:
        return derivative(self.operand) / (Integer(2) * SquareRoot(at(self.operand)))

    @property
    @cached
    def value_shape(self) -> tuple[()]:
        return ()

    @property
    @cached
    def free_indices(self) -> tuple[tuple[Index, int | AbstractExtent], ...]:
        return self.operand.free_indices

    @property
    @cached
    def argument_spaces(self) -> tuple[()]:
        return ()

    @property
    @cached
    def scalar_type(self) -> NumericalScalarType:
        return numerical_type(self.operand.scalar_type)

    @property
    @cached
    def domain(self) -> FieldDomain | None:
        return self.operand.domain

    @override
    def _validate(self) -> None:
        _scalar_operand(self.operand)


@final
class Logarithm(AbstractExpression):
    identifier = "uflx.Logarithm"
    is_terminal = False
    is_pointwise = True
    requires_matching_domains = False
    value_fields = ("operand",)
    index_fields = labels = binding_fields = scope = commuting = ()
    operand: AbstractExpression

    def forward_derivative(self, at: Transform, derivative: Transform) -> AbstractExpression:
        return derivative(self.operand) / at(self.operand)

    @property
    @cached
    def value_shape(self) -> tuple[()]:
        return ()

    @property
    @cached
    def free_indices(self) -> tuple[tuple[Index, int | AbstractExtent], ...]:
        return self.operand.free_indices

    @property
    @cached
    def argument_spaces(self) -> tuple[()]:
        return ()

    @property
    @cached
    def scalar_type(self) -> NumericalScalarType:
        return numerical_type(self.operand.scalar_type)

    @property
    @cached
    def domain(self) -> FieldDomain | None:
        return self.operand.domain

    @override
    def _validate(self) -> None:
        _scalar_operand(self.operand)


def _scalar_operand(f: AbstractExpression, nonlinear: bool = True) -> None:
    _ = numerical_type(f.scalar_type)
    if f.value_shape != ():
        raise ValueError("operation requires a scalar")
    if nonlinear and f.argument_spaces != ():
        raise ValueError("nonlinear operand has argument spaces")
