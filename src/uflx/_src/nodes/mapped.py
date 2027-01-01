# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Transport of fields and changes between reference and physical components."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .domains import (
    AbstractReferenceCell,
    Domain,
    ParametrisedDomain,
    ambient_dimension,
    intrinsic_dimension,
)
from .expressions import AbstractExpression

if TYPE_CHECKING:
    from .. import types
    from .indices import AbstractExtent


def mapped_shape(
    law: types.TransformationLaw,
    shape: tuple[int | AbstractExtent, ...],
    domain: ParametrisedDomain | Domain | AbstractReferenceCell,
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


def validate_reference_field(
    expression: AbstractExpression, domain: Domain | ParametrisedDomain
) -> None:
    """Check that each physical cell can read the supplied reference field."""
    from ..maps import on_reference_cell

    source, target = expression.domain, domain
    match target:
        case Domain():
            factors = source if isinstance(source, tuple) else (source,)
            if not all(
                isinstance(d, AbstractReferenceCell)
                or (isinstance(d, Domain) and d.dimension == ambient_dimension(d))
                for d in factors
            ):
                raise ValueError("Expected full-dimensional source domains or reference cells")

            if source is None or intrinsic_dimension(source) != target.dimension:
                raise ValueError("Source and target dimensions must agree")

        case ParametrisedDomain():
            if source not in (None, target.source):
                for cell in target:
                    _ = on_reference_cell(expression, cell)

        case _:
            raise TypeError("Expected a physical domain")
