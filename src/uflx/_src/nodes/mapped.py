# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Mapped spaces and their physical component shapes."""

from __future__ import annotations

from typing import TYPE_CHECKING, final

from typing_extensions import override

from . import protocols, scalar_types
from .caching import cached
from .domains import (
    AbstractReferenceCell,
    Domain,
    ambient_dimension,
    intrinsic_dimension,
    reference_topology,
)
from .maps import DomainMap
from .spaces import AbstractSpace, unconjugated_space

if TYPE_CHECKING:
    from .. import types
    from .indices import AbstractExtent


def mapped_shape(
    law: types.TransformationLaw,
    shape: tuple[int | AbstractExtent, ...],
    chart: DomainMap | Domain | AbstractReferenceCell,
    *,
    inverse_map: bool = False,
) -> tuple[int | AbstractExtent, ...]:
    """Change the trailing axis extents between reference and physical coordinates."""
    return component_shape(
        law, shape, intrinsic_dimension(chart), ambient_dimension(chart), inverse_map=inverse_map
    )


def component_shape(
    law: types.TransformationLaw,
    shape: tuple[int | AbstractExtent, ...],
    source: int | AbstractExtent,
    target: int | AbstractExtent,
    *,
    inverse_map: bool,
) -> tuple[int | AbstractExtent, ...]:
    """Transform the trailing axes using the dimensions of the chart."""
    from ..transformations import transformation_law

    variances, _ = transformation_law(*law)
    rank = len(variances)
    if inverse_map:
        source, target = target, source

    if rank > 0 and shape[-rank:] != (source,) * rank:
        raise ValueError("transformed axes have the wrong extent")

    return (*shape[: len(shape) - rank], *(target,) * rank)


def mapped_representation(space: object) -> protocols.MappedFunctionSpace | None:
    """Conjugation preserves the real chart transformation and coefficient layout."""

    space = unconjugated_space(space)
    if isinstance(space, protocols.MappedFunctionSpace) and isinstance(space.domain, DomainMap):
        return space

    return None


@final
class MappedSpace(AbstractSpace):
    """Transport a space to a target domain using one law for the whole field."""

    identifier = "uflx.MappedSpace"

    reference_space: AbstractSpace
    target: DomainMap | Domain | AbstractReferenceCell
    law: types.TransformationLaw

    @property
    def domain(self) -> DomainMap | Domain | AbstractReferenceCell:
        return self.target

    @property
    def scalar_type(self) -> scalar_types.NumericalScalarType:
        return self.reference_space.scalar_type

    @property
    def argument_spaces(self) -> tuple[types.Argument[AbstractSpace], ...]:
        return self.reference_space.argument_spaces

    @property
    @cached
    def value_shape(self) -> tuple[int | AbstractExtent, ...]:
        return mapped_shape(self.law, self.reference_space.value_shape, self.target)

    @override
    def _validate(self) -> None:
        domain = self.reference_space.domain
        if isinstance(self.target, Domain):
            factors = domain if isinstance(domain, tuple) else (domain,)
            if not all(
                isinstance(d, AbstractReferenceCell)
                or (isinstance(d, Domain) and d.dimension == d.geometric_dimension)
                for d in factors
            ):
                raise ValueError("Expected full-dimensional source domains or reference cells")

            if domain is None or intrinsic_dimension(domain) != self.target.dimension:
                raise ValueError("Source and target dimensions must agree")

        elif isinstance(self.target, AbstractReferenceCell):
            if not isinstance(domain, tuple) or domain != self.target.factors:
                raise ValueError("Expected the ordered factors of the reference cell")

            if self.law != ((), 0):
                raise ValueError("Identifying product coordinates preserves components")

        elif isinstance(domain, tuple):
            if any(cell.source.factors != domain for cell in self.target):
                raise ValueError("reference factors must match every chart cell in order")
        elif domain != reference_topology(self.target):
            raise ValueError("a mapped field space requires a space on the chart topology")

        if self.argument_spaces != ():
            raise ValueError("a mapped field space cannot have argument spaces")

        _ = self.value_shape
