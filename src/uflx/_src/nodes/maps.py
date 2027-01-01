# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Maps between domains and pull-backs along them."""

from __future__ import annotations

from typing import TYPE_CHECKING, final

from typing_extensions import override

from . import scalar_types
from .base import Base, operand, value
from .caching import cached
from .domains import (
    AbstractReferenceCell,
    DisjointUnion,
    Domain,
    parametrisation_source,
    reference_topology,
)
from .expressions import AbstractExpression

if TYPE_CHECKING:
    from .. import types
    from .indices import AbstractExtent, Index


@final
class Inclusion(Base):
    """The fixed inclusion of one cell in a topology or parametrised domain."""

    identifier = "uflx.Inclusion"

    target: AbstractReferenceCell | DisjointUnion | Domain
    slot: int
    coordinates: AbstractExpression | tuple[()]

    @property
    @cached
    def topology(self) -> AbstractReferenceCell | DisjointUnion:
        if self.coordinates == ():
            if isinstance(self.target, Domain):
                raise TypeError("a physical cell requires coordinates")

            return reference_topology(self.target)

        if not isinstance(self.target, Domain):
            raise TypeError("reference cells have intrinsic coordinates")

        if not isinstance(self.coordinates, AbstractExpression):
            raise TypeError("expected a coordinate expression")

        return parametrisation_source(self.coordinates, self.target)

    @property
    @cached
    def source(self) -> AbstractReferenceCell:
        return self.topology.cell_types[self.slot]

    @property
    def free_indices(self) -> tuple[()]:
        return ()

    @override
    def _validate(self) -> None:
        if type(self.slot) is not int:
            raise TypeError("cell slot must be an integer")

        if not 0 <= self.slot < len(self.topology.cell_types):
            raise ValueError("invalid cell slot")

        if not isinstance(self.source, AbstractReferenceCell):
            raise ValueError("cell must be a reference cell")


@final
class PullBack(AbstractExpression):
    """Read a field on a cell or transport it to a physical domain.

    A domain records where reference components live after transport.
    Its coordinates are supplied by the enclosing cell read.
    """

    identifier = "uflx.PullBack"
    is_pointwise = False

    expression: AbstractExpression = value()
    map: Inclusion | Domain = operand()
    law: types.TransformationLaw
    linear_in = ((expression,),)

    @property
    @cached
    def value_shape(self) -> tuple[int | AbstractExtent, ...]:
        from .mapped import mapped_shape

        if isinstance(self.map, Domain):
            return mapped_shape(self.law, self.expression.value_shape, self.map)

        return self.expression.value_shape

    @property
    @override
    @cached
    def free_indices(self) -> tuple[tuple[Index, int | AbstractExtent], ...]:
        return self.expression.free_indices

    @property
    @cached
    def scalar_type(self) -> scalar_types.ExpressionScalarType:
        if isinstance(self.map, Domain):
            return scalar_types.numerical_type(self.expression.scalar_type)

        return self.expression.scalar_type

    @property
    @cached
    def domain(self) -> types.FieldDomain | None:
        return self.map if isinstance(self.map, Domain) else self.map.source

    @override
    def _validate(self) -> None:
        from ..transformations import composition
        from .mapped import validate_reference_field

        if isinstance(self.map, Domain):
            validate_reference_field(self.expression, self.map)
            _ = self.value_shape
            return

        if not isinstance(self.map, Inclusion):
            raise TypeError("expected a cell inclusion or physical domain")

        if self.law != composition:
            raise ValueError("component transformations require a physical domain")

        if self.expression.domain not in (None, self.map.target):
            raise ValueError("pull-back target differs from expression domain")
