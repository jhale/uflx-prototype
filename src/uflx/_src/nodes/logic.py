# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Boolean comparison and conditional selection."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, final

from typing_extensions import override

from ..typing import ExpressionScalarType
from .base import value
from .caching import cached
from .expressions import AbstractExpression
from .scalar_types import common_scalar_type
from .structure import common_operand_domain

if TYPE_CHECKING:
    from .domains import FieldDomain
    from .indices import AbstractExtent


@final
class LessThan(AbstractExpression):
    identifier = "uflx.LessThan"
    is_terminal = False
    is_pointwise = True
    requires_matching_domains = True
    first: AbstractExpression = value()
    second: AbstractExpression = value()

    @property
    def scalar_type(self) -> Literal["boolean"]:
        return "boolean"

    @property
    def value_shape(self) -> tuple[()]:
        return ()

    @property
    def domain(self) -> FieldDomain | None:
        return common_operand_domain(self)

    @override
    def _validate(self) -> None:
        for operand in (self.first, self.second):
            if (
                operand.scalar_type != "real"
                or operand.value_shape != ()
                or operand.argument_spaces != ()
            ):
                raise ValueError("comparison requires real scalar fields")


@final
class Conditional(AbstractExpression):
    identifier = "uflx.Conditional"
    is_terminal = False
    is_pointwise = True
    requires_matching_domains = True
    predicate: AbstractExpression = value()
    true_value: AbstractExpression = value()
    false_value: AbstractExpression = value()
    linear_in = ((true_value, false_value),)

    @property
    @cached
    def scalar_type(self) -> ExpressionScalarType:
        return common_scalar_type(self.true_value, self.false_value)

    @property
    def value_shape(self) -> tuple[int | AbstractExtent, ...]:
        return self.true_value.value_shape

    @property
    def domain(self) -> FieldDomain | None:
        return common_operand_domain(self)

    @override
    def _validate(self) -> None:
        if (
            self.predicate.scalar_type != "boolean"
            or self.predicate.value_shape != ()
            or self.predicate.argument_spaces != ()
        ):
            raise ValueError("selection requires a scalar Boolean predicate")
        if self.true_value.value_shape != self.false_value.value_shape:
            raise ValueError("conditional branch shapes differ")
