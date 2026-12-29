# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Maps between domains and pull-backs along them."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, final

from typing_extensions import override

from . import scalar_types
from .base import Base, operand, value
from .caching import cached
from .domains import (
    AbstractReferenceCell,
    AbstractTopology,
    Chart,
    CoordinateDomain,
    Domain,
    is_coordinate_domain,
    is_spatial_domain,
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
    """The fixed inclusion of one cell in a topology or physical chart."""

    identifier = "uflx.Inclusion"

    target: AbstractTopology | Chart
    slot: int

    @property
    @cached
    def source(self) -> AbstractReferenceCell:
        return reference_topology(self.target).cell_types[self.slot]

    @property
    def free_indices(self) -> tuple[()]:
        return ()

    @override
    def _validate(self) -> None:
        if type(self.slot) is not int:
            raise TypeError("cell slot must be an integer")

        if not 0 <= self.slot < len(reference_topology(self.target).cell_types):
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
    def free_indices(self) -> tuple[tuple[Index, int | AbstractExtent], ...]:
        return self.expression.free_indices

    @override
    def _validate(self) -> None:
        validate_coordinates(self.expression, self.target)
        source = self.source
        if not (
            isinstance(source, AbstractTopology)
            or is_coordinate_domain(source)
            or (isinstance(source, tuple) and is_spatial_domain(source))
        ):
            raise TypeError("expected a coordinate domain as source")

        if self.expression.domain not in (None, source):
            raise ValueError("coordinate expression belongs to a different source domain")


@final
class PullBack(AbstractExpression):
    identifier = "uflx.PullBack"
    is_pointwise = False
    expression: AbstractExpression = value()
    map: DomainMap | Inclusion | Chart = operand()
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
        if not isinstance(phi, DomainMap) or not depends(phi.expression):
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
        if isinstance(self.map, Chart):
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
        from .validation import merge_indices

        if isinstance(self.map, DomainMap):
            return merge_indices(self.expression.free_indices, self.map.free_indices)

        return self.expression.free_indices

    @property
    @cached
    def scalar_type(self) -> scalar_types.ExpressionScalarType:
        return self.expression.scalar_type

    @property
    @cached
    def domain(self) -> types.FieldDomain | None:
        if isinstance(self.map, Chart):
            return self.map if self.inverse else self.map.source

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
        match self.map:
            case Chart() as chart:
                _validate_transport(self, chart)
                return
            case DomainMap() | Inclusion():
                if self.inverse or self.law != ((), 0):
                    raise ValueError("Point and cell reads preserve components")
            case _:
                raise TypeError("expected a coordinate map, cell inclusion or chart")

        if isinstance(self.map, DomainMap) and isinstance(self.expression.domain, tuple):
            _ = self.domain
        elif self.expression.domain not in (None, self.map.target):
            raise ValueError("pull-back target differs from expression domain")

        _ = self.free_indices


def _validate_transport(read: PullBack, chart: Chart) -> None:
    """Check a component law and its reference or physical field."""
    from ..maps import on_reference_cell
    from .scalar_types import numerical_type

    _ = numerical_type(read.scalar_type)
    _ = read.value_shape

    target = chart.source if read.inverse else chart
    if read.expression.domain in (None, target):
        return

    if not read.inverse:
        raise ValueError("reference value requires a field on the chart")

    for cell in chart:
        _ = on_reference_cell(read.expression, cell)
