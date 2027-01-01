# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Transport of fields and changes between reference and physical components."""

from __future__ import annotations

from typing import TYPE_CHECKING, final

from typing_extensions import override

from . import scalar_types
from .base import value
from .caching import cached
from .domains import (
    AbstractReferenceCell,
    Domain,
    ambient_dimension,
    intrinsic_dimension,
)
from .expressions import AbstractExpression

if TYPE_CHECKING:
    from .. import types
    from .indices import AbstractExtent, Index


def mapped_shape(
    law: types.TransformationLaw,
    shape: tuple[int | AbstractExtent, ...],
    domain: Domain | AbstractReferenceCell,
    *,
    inverse_map: bool = False,
) -> tuple[int | AbstractExtent, ...]:
    """Change the trailing axis extents between reference and physical coordinates."""
    source, target = intrinsic_dimension(domain), ambient_dimension(domain)
    if inverse_map:
        source, target = target, source

    return component_shape(law, shape, source, target)


def component_shape(
    law: types.TransformationLaw,
    shape: tuple[int | AbstractExtent, ...],
    source: int | AbstractExtent,
    target: int | AbstractExtent,
) -> tuple[int | AbstractExtent, ...]:
    """Transform the trailing axes using the dimensions of the parametrised domain."""
    from ..transformations import transformation_law

    variances, _ = transformation_law(*law)
    rank = len(variances)
    if rank > 0 and shape[-rank:] != (source,) * rank:
        raise ValueError("transformed axes have the wrong extent")

    return (*shape[: len(shape) - rank], *(target,) * rank)


def validate_reference_field(expression: AbstractExpression, domain: Domain) -> None:
    """Check the dimensions of the reference field and physical target."""
    source = expression.domain
    if source is None:
        return

    factors = source if isinstance(source, tuple) else (source,)
    if not all(
        isinstance(d, AbstractReferenceCell)
        or (isinstance(d, Domain) and d.dimension == ambient_dimension(d))
        for d in factors
    ):
        raise ValueError("Expected full-dimensional source domains or reference cells")

    if intrinsic_dimension(source) != domain.dimension:
        raise ValueError("Source and target dimensions must agree")


@final
class PullBack(AbstractExpression):
    """Symbolic transport of reference components to a physical domain."""

    identifier = "uflx.PullBack"
    is_pointwise = False

    expression: AbstractExpression = value()
    target: Domain
    law: types.TransformationLaw
    linear_in = ((expression,),)

    @property
    @cached
    def value_shape(self) -> tuple[int | AbstractExtent, ...]:
        return mapped_shape(self.law, self.expression.value_shape, self.target)

    @property
    @override
    @cached
    def free_indices(self) -> tuple[tuple[Index, int | AbstractExtent], ...]:
        return self.expression.free_indices

    @property
    @cached
    def scalar_type(self) -> scalar_types.ExpressionScalarType:
        return scalar_types.numerical_type(self.expression.scalar_type)

    @property
    def domain(self) -> Domain:
        return self.target

    @override
    def _validate(self) -> None:
        if not isinstance(self.target, Domain):
            raise TypeError("expected a physical domain")

        validate_reference_field(self.expression, self.target)
        _ = self.value_shape
