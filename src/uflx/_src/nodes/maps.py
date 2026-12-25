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
from .arguments import argument_leaves
from .base import Base, operand, value
from .caching import cached
from .domains import (
    AbstractCoordinateDomain,
    AbstractDomain,
    coordinate_dimension,
    is_coordinate_expression,
    is_coordinate_product,
    replace_factor,
)
from .expressions import AbstractExpression
from .topology import AbstractTopology

if TYPE_CHECKING:
    from .. import types
    from .domains import AbstractCoordinateDomain
    from .indices import AbstractExtent, Index
    from .meshes import CellMap, SideMap


@final
class DomainMap(Base):
    identifier = "uflx.DomainMap"
    source: AbstractCoordinateDomain | AbstractTopology | tuple[types.SpatialDomain, ...]
    parameterisation: AbstractExpression = operand()
    target: types.Argument[AbstractCoordinateDomain]

    @property
    @cached
    def free_indices(self) -> tuple[tuple[Index, int | AbstractExtent], ...]:
        return self.parameterisation.free_indices

    @override
    def _validate(self) -> None:
        if not is_coordinate_product(self.target) or not (
            isinstance(self.source, AbstractTopology)
            or isinstance(self.source, AbstractCoordinateDomain)
            or (
                isinstance(self.source, tuple)
                and all(isinstance(d, AbstractDomain) for d in argument_leaves(self.source))
            )
        ):
            raise TypeError("expected coordinate domains for the map")
        f = self.parameterisation
        if f.domain not in (None, self.source):
            raise ValueError("parameterisation domain differs")
        if not is_coordinate_expression(f, self.target):
            raise ValueError("invalid coordinate expression")
        _ = coordinate_dimension(self.source)


@final
class PullBack(AbstractExpression):
    identifier = "uflx.PullBack"
    is_terminal = False
    is_pointwise = False
    requires_matching_domains = False
    expression: AbstractExpression = value()
    map: DomainMap | SideMap | CellMap = operand()

    def forward_derivative(
        self,
        at: Callable[[AbstractExpression], AbstractExpression],
        derivative: Callable[[AbstractExpression], AbstractExpression],
        depends: Callable[[AbstractExpression], bool],
    ) -> AbstractExpression:
        """Vary the field and the evaluation point independently."""
        from ..calculus import gradient
        from ..indices import derived_index
        from ..rules.coordinates import mapped_coordinates, pullback_target
        from ..tensors import index_sum

        f, phi = self.expression, self.map
        if not isinstance(phi, DomainMap) or not depends(phi.parameterisation):
            return PullBack(derivative(f), phi)

        point = DomainMap(phi.source, at(phi.parameterisation), phi.target)
        target = pullback_target(f, phi)
        G = PullBack(gradient(at(f), target), point)
        velocity = derivative(mapped_coordinates(target, phi))
        j = derived_index("uflx.evaluation", G, velocity)
        motion = index_sum(G[..., j] * velocity[j], (j,))
        return PullBack(derivative(f), point) + motion if depends(f) else motion

    @property
    @cached
    def value_shape(self) -> tuple[int | AbstractExtent, ...]:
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
        target = self.expression.domain
        if (
            isinstance(self.map, DomainMap)
            and isinstance(target, tuple)
            and target != self.map.target
        ):
            if not isinstance(self.map.source, AbstractCoordinateDomain):
                raise ValueError("a factorwise map requires a coordinate parameter domain")
            return replace_factor(target, self.map.target, self.map.source)
        return self.map.source

    @override
    def _validate(self) -> None:
        from .validation import merge_indices

        if isinstance(self.map, DomainMap) and isinstance(self.expression.domain, tuple):
            _ = self.domain
        elif self.expression.domain not in (None, self.map.target):
            raise ValueError("pull-back target differs from expression domain")
        _ = merge_indices(self.expression.free_indices, self.map.free_indices)
