# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Maps between domains and pull-backs along them."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, final

from typing_extensions import override

from . import scalar_types
from .base import Base, operand, value
from .caching import cached
from .domains import (
    AbstractReferenceCell,
    CoordinateDomain,
    DisjointUnion,
    Domain,
    is_coordinate_domain,
    is_spatial_domain,
    parametrisation_source,
    reference_topology,
    replace_factor,
    validate_coordinates,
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


@dataclass(frozen=True, slots=True)
class Coordinates:
    """A standalone coordinate specification for composition and sampling.

    This record is outside the graph. A pull-back stores its coordinate
    expression as an operand and its endpoints as structural information.
    """

    source: CoordinateDomain | DisjointUnion | tuple[types.SpatialDomain, ...]
    expression: AbstractExpression
    target: types.Argument[CoordinateDomain] | Domain

    @property
    def free_indices(self) -> tuple[tuple[Index, int | AbstractExtent], ...]:
        return self.expression.free_indices

    def __getitem__(self, slot: int) -> Inclusion:
        """Select a cell when these coordinates parametrise a physical region."""
        from ..maps import cell_map

        if not isinstance(self.target, Domain):
            raise TypeError("cell selection requires a physical target")

        return cell_map(self.target, slot, self.expression)

    def __iter__(self) -> Iterator[Inclusion]:
        if not isinstance(self.source, AbstractReferenceCell | DisjointUnion):
            raise TypeError("expected a reference topology")

        for slot in range(len(self.source.cell_types)):
            yield self[slot]

    def __post_init__(self) -> None:
        validate_coordinates(self.expression, self.target)
        source = self.source
        if not (
            isinstance(source, DisjointUnion)
            or is_coordinate_domain(source)
            or (isinstance(source, tuple) and is_spatial_domain(source))
        ):
            raise TypeError("expected a coordinate domain as source")

        if self.expression.domain not in (None, source):
            raise ValueError("coordinate expression belongs to a different source domain")


@final
class InverseMap(Base):
    """Local inverse of a physical domain's parametrisation."""

    identifier = "uflx.InverseMap"
    source: Domain

    @override
    def _validate(self) -> None:
        if not isinstance(self.source, Domain):
            raise TypeError("Expected a physical domain")


@final
class PullBack(AbstractExpression):
    """Read a field along a coordinate map, cell inclusion or inverse parametrisation."""

    identifier = "uflx.PullBack"
    is_pointwise = False

    expression: AbstractExpression = value()
    map: AbstractExpression | Inclusion | InverseMap = operand()
    law: types.TransformationLaw
    endpoints: (
        tuple[()]
        | tuple[
            CoordinateDomain | DisjointUnion | tuple[types.SpatialDomain, ...],
            types.Argument[CoordinateDomain] | Domain,
        ]
    )

    @property
    @cached
    def mapping(self) -> Coordinates | Inclusion | InverseMap:
        """Group the coordinates and their domains for geometric rules."""
        if isinstance(self.map, AbstractExpression):
            if len(self.endpoints) != 2:
                raise ValueError("coordinate reads require source and target domains")

            source, target = self.endpoints
            return Coordinates(source, self.map, target)

        if self.endpoints != ():
            raise ValueError("only coordinate reads have explicit endpoints")

        return self.map

    def forward_derivative(
        self,
        at: Callable[[AbstractExpression], AbstractExpression],
        d: Callable[[AbstractExpression], AbstractExpression],
        depends: Callable[[AbstractExpression], bool],
    ) -> AbstractExpression:
        """Vary the field and the evaluation point independently."""
        from ..maps import pull_back
        from ..rules.coordinates import mapped_coordinates, pullback_motion, pullback_target
        from ..rules.gradients import gradient_component

        f, phi = self.expression, self.mapping
        if not isinstance(phi, Coordinates) or not depends(phi.expression):
            from ..algorithms.reconstruction import map_values

            return map_values(self, d)

        point = Coordinates(phi.source, at(phi.expression), phi.target)
        target = pullback_target(f, phi)
        velocity = d(mapped_coordinates(target, phi))
        motion = pullback_motion(at(f), point, target, velocity, gradient_component)

        return pull_back(d(f), point) + motion if depends(f) else motion

    @property
    @cached
    def value_shape(self) -> tuple[int | AbstractExtent, ...]:
        from .mapped import mapped_shape

        if isinstance(self.map, InverseMap):
            return mapped_shape(self.law, self.expression.value_shape, self.map.source)

        return self.expression.value_shape

    @property
    @override
    @cached
    def free_indices(self) -> tuple[tuple[Index, int | AbstractExtent], ...]:
        from .validation import merge_indices

        if isinstance(self.map, AbstractExpression):
            return merge_indices(self.expression.free_indices, self.map.free_indices)

        return self.expression.free_indices

    @property
    @cached
    def scalar_type(self) -> scalar_types.ExpressionScalarType:
        if isinstance(self.map, InverseMap):
            return scalar_types.numerical_type(self.expression.scalar_type)

        return self.expression.scalar_type

    @property
    @cached
    def domain(self) -> types.FieldDomain | None:
        mapping = self.mapping
        target = self.expression.domain
        if (
            isinstance(mapping, Coordinates)
            and isinstance(target, tuple)
            and target != mapping.target
        ):
            if not is_coordinate_domain(mapping.source):
                raise ValueError("a factorwise map requires a coordinate parameter domain")

            return replace_factor(target, mapping.target, mapping.source)

        return mapping.source

    @override
    def _validate(self) -> None:
        from ..transformations import composition
        from .mapped import validate_reference_field

        mapping = self.mapping
        if isinstance(mapping, InverseMap):
            validate_reference_field(self.expression, mapping.source)
            _ = self.value_shape
            return

        if not isinstance(mapping, Coordinates | Inclusion):
            raise TypeError("expected a coordinate map, cell inclusion or inverse parametrisation")

        if self.law != composition:
            raise ValueError("component transformations require an inverse parametrisation")

        if isinstance(mapping, Coordinates) and isinstance(self.expression.domain, tuple):
            _ = self.domain
        elif self.expression.domain not in (None, mapping.target):
            raise ValueError("pull-back target differs from expression domain")

        _ = self.free_indices
