# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Maps between domains and pull-backs along them."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, final

from typing_extensions import override

from . import scalar_types
from .base import Base, operand, value
from .caching import cached
from .domains import (
    AbstractReferenceCell,
    AbstractTopology,
    CoordinateDomain,
    Domain,
    ambient_dimension,
    is_coordinate_domain,
    is_coordinate_expression,
    is_coordinate_product,
    is_point_domain,
    is_spatial_domain,
    replace_factor,
)
from .expressions import AbstractExpression

if TYPE_CHECKING:
    from .. import types
    from .indices import AbstractExtent, Index


@final
class Inclusion(Base):
    """The fixed inclusion of one cell in a topology or physical chart."""

    identifier = "uflx.Inclusion"

    target: AbstractTopology | DomainMap
    slot: int

    @property
    def source(self) -> AbstractReferenceCell:
        return self.target.topology.cell_types[self.slot]

    @property
    def free_indices(self) -> tuple[()]:
        return ()

    @override
    def _validate(self) -> None:
        if type(self.slot) is not int:
            raise TypeError("cell slot must be an integer")

        if not isinstance(self.target, AbstractTopology | DomainMap):
            raise TypeError("a cell inclusion needs a topology or chart")

        if not 0 <= self.slot < len(self.target.topology.cell_types):
            raise ValueError("invalid cell slot")

        if not isinstance(self.source, AbstractReferenceCell):
            raise ValueError("cell must be a reference cell")


@final
class DomainMap(Base):
    """An expression giving target coordinates on a source domain."""

    identifier = "uflx.DomainMap"

    source: CoordinateDomain | AbstractTopology | tuple[types.SpatialDomain, ...]
    expression: AbstractExpression = operand()
    target: types.Argument[CoordinateDomain] | Domain

    @property
    def is_chart(self) -> bool:
        """A parametrisation of a physical domain by reference cells."""
        return isinstance(self.target, Domain) and isinstance(self.source, AbstractTopology)

    @property
    def topology(self) -> AbstractTopology:
        if not self.is_chart or not isinstance(self.source, AbstractTopology):
            raise TypeError("expected a coordinate chart on reference cells")

        return self.source

    @property
    def ambient_domain(self) -> CoordinateDomain:
        from ..spaces import value_space

        if not isinstance(self.target, Domain):
            raise TypeError("expected a physical chart")

        return value_space((self.target.geometric_dimension,))

    def __getitem__(self, slot: int) -> Inclusion:
        from ..maps import cell_map

        return cell_map(self, slot)

    def __iter__(self) -> Iterator[Inclusion]:
        for slot in range(len(self.topology.cell_types)):
            yield self[slot]

    @property
    def free_indices(self) -> tuple[tuple[Index, int | AbstractExtent], ...]:
        return self.expression.free_indices

    @override
    def _validate(self) -> None:
        if not isinstance(self.expression, AbstractExpression):
            raise TypeError("expected a coordinate expression")

        match self.source, self.target:
            case AbstractTopology() as topology, Domain() as target:
                _validate_chart(topology, self.expression, target)

            case source, Domain() as target:
                if not is_point_domain(source) or self.expression.domain is not None:
                    raise ValueError("expected a domain-independent point")

                if not is_coordinate_expression(self.expression, target):
                    raise ValueError("invalid point coordinates")

            case source, target:
                _validate_coordinates(source, self.expression, target)


def _validate_chart(topology: AbstractTopology, x: AbstractExpression, target: Domain) -> None:
    """A chart supplies one coordinate field for the entire topology."""
    if any(not isinstance(K, AbstractReferenceCell) for K in topology.cell_types):
        raise ValueError("chart cells must be reference cells")

    if x.free_indices != ():
        raise ValueError("chart coordinates must have no free indices")

    if x.domain != topology or not is_coordinate_expression(x, target):
        raise ValueError("invalid chart coordinates")

    if topology.dimension != target.dimension:
        raise ValueError("chart and domain dimensions differ")


def _validate_coordinates(
    source: CoordinateDomain | AbstractTopology | tuple[types.SpatialDomain, ...],
    x: AbstractExpression,
    target: types.FieldDomain,
) -> None:
    """A substitution may select a factor of a product of coordinate domains."""
    if not is_coordinate_product(target) or not (
        isinstance(source, AbstractTopology)
        or is_coordinate_domain(source)
        or (isinstance(source, tuple) and is_spatial_domain(source))
    ):
        raise TypeError("expected coordinate domains for the map")

    if x.domain not in (None, source):
        raise ValueError("parameterisation domain differs")

    if not is_coordinate_expression(x, target):
        raise ValueError("invalid coordinate expression")

    _ = ambient_dimension(source)


@final
class PullBack(AbstractExpression):
    identifier = "uflx.PullBack"
    is_pointwise = False
    expression: AbstractExpression = value()
    map: DomainMap | Inclusion = operand()
    law: types.TransformationLaw
    inverse: bool

    def forward_derivative(
        self,
        at: Callable[[AbstractExpression], AbstractExpression],
        d: Callable[[AbstractExpression], AbstractExpression],
        depends: Callable[[AbstractExpression], bool],
    ) -> AbstractExpression:
        """Vary the field and the evaluation point independently."""
        from ..maps import domain_map, pull_back
        from ..rules.coordinates import mapped_coordinates, pullback_motion, pullback_target
        from ..rules.gradients import gradient_component

        f, phi = self.expression, self.map
        if isinstance(phi, Inclusion) or phi.is_chart or not depends(phi.expression):
            from ..algorithms.reconstruction import map_values

            return map_values(self, d)

        point = domain_map(phi.source, at(phi.expression), phi.target)
        target = pullback_target(f, phi)
        velocity = d(mapped_coordinates(target, phi))
        motion = pullback_motion(at(f), point, target, velocity, gradient_component)

        return pull_back(d(f), point) + motion if depends(f) else motion

    @property
    @cached
    def value_shape(self) -> tuple[int | AbstractExtent, ...]:
        if isinstance(self.map, DomainMap) and self.map.is_chart:
            from .mapped import mapped_shape

            return mapped_shape(
                self.law,
                self.expression.value_shape,
                self.map,
                inverse_map=not self.inverse,
            )

        return self.expression.value_shape

    @property
    @override
    @cached
    def free_indices(self) -> tuple[tuple[Index, int | AbstractExtent], ...]:
        return tuple((dict(self.expression.free_indices) | dict(self.map.free_indices)).items())

    @property
    @cached
    def scalar_type(self) -> scalar_types.ExpressionScalarType:
        return self.expression.scalar_type

    @property
    @cached
    def domain(self) -> types.FieldDomain | None:
        if isinstance(self.map, DomainMap) and self.map.is_chart:
            return self.map if self.inverse else self.map.topology

        target = self.expression.domain
        if (
            isinstance(self.map, DomainMap)
            and isinstance(target, tuple)
            and target != self.map.target
        ):
            if not is_coordinate_domain(self.map.source):
                raise ValueError("a factorwise map requires a coordinate parameter domain")

            return replace_factor(target, self.map.target, self.map.source)

        return self.map.source

    @override
    def _validate(self) -> None:
        from .validation import merge_indices

        if isinstance(self.map, DomainMap) and self.map.is_chart:
            from ..maps import on_reference_cell
            from .scalar_types import numerical_type

            _ = numerical_type(self.scalar_type)
            _ = self.value_shape
            target = self.map.topology if self.inverse else self.map
            if self.expression.domain not in (None, target):
                if not self.inverse:
                    raise ValueError("reference value requires a field on the chart")

                for cell in self.map:
                    _ = on_reference_cell(self.expression, cell)

            return

        if self.inverse or self.law != ((), 0):
            raise ValueError("Point and cell reads preserve components")

        if isinstance(self.map, DomainMap) and isinstance(self.expression.domain, tuple):
            _ = self.domain
        elif self.expression.domain not in (None, self.map.target):
            raise ValueError("pull-back target differs from expression domain")

        _ = merge_indices(self.expression.free_indices, self.map.free_indices)
