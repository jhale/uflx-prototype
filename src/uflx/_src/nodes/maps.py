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

from ..typing import ExpressionScalarType
from .arguments import argument_leaves
from .base import Base
from .caching import cached
from .domains import (
    AbstractDomain,
    coordinate_dimension,
    is_coordinate_domain,
    is_coordinate_expression,
    is_coordinate_product,
    replace_factor,
)
from .expressions import AbstractExpression
from .topology import AbstractTopology

if TYPE_CHECKING:
    from ..typing import Argument
    from ..typing.nodes import ArgumentSpaces, Transform
    from .domains import AbstractCoordinateDomain, FieldDomain, SpatialDomain
    from .indices import AbstractExtent, Index
    from .meshes import CellMap, SideMap


@final
class DomainMap(Base):
    identifier = "uflx.DomainMap"
    value_fields = labels = binding_fields = scope = ()
    source: AbstractCoordinateDomain | AbstractTopology | tuple[SpatialDomain, ...]
    parameterisation: AbstractExpression
    target: Argument[AbstractCoordinateDomain]

    @override
    def operand_fields(self, *, fixed_geometry: bool) -> tuple[str, ...]:
        return () if fixed_geometry else ("parameterisation",)

    @property
    @cached
    def free_indices(self) -> tuple[tuple[Index, int | AbstractExtent], ...]:
        return self.parameterisation.free_indices

    @override
    def _validate(self) -> None:
        if not is_coordinate_product(self.target) or not (
            isinstance(self.source, AbstractTopology)
            or is_coordinate_domain(self.source)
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
    value_fields = commuting = ("expression",)
    labels = binding_fields = scope = ()
    expression: AbstractExpression
    map: DomainMap | SideMap | CellMap

    @property
    def evaluation_map(self) -> DomainMap | None:
        """A full evaluation has a position in the field's own coordinate system."""
        if isinstance(self.map, DomainMap) and self.expression.domain == self.map.target:
            return self.map
        return None

    @override
    def operand_fields(self, *, fixed_geometry: bool) -> tuple[str, ...]:
        if not fixed_geometry and self.evaluation_map is not None:
            return (*self.value_fields, "map")
        return self.value_fields

    def forward_derivative_with_dependencies(
        self, at: Transform, derivative: Transform, depends: Callable[[AbstractExpression], bool]
    ) -> AbstractExpression:
        """Vary the field and the evaluation point independently."""
        from ..algorithms.names import derived_indices
        from ..calculus import gradient
        from ..tensors import component_tensor, index_sum

        f, phi = self.expression, self.evaluation_map
        if phi is None or not depends(phi.parameterisation):
            return PullBack(derivative(f), self.map)

        point = DomainMap(phi.source, at(phi.parameterisation), phi.target)
        G = PullBack(gradient(at(f), phi.target), point)
        velocity = derivative(phi.parameterisation)
        *axes, j = derived_indices("uflx.evaluation", (G, velocity), len(G.value_shape))
        entry = index_sum(G[*axes, j] * velocity[j], (j,))
        motion = component_tensor(entry, tuple(axes))
        return PullBack(derivative(f), point) + motion if depends(f) else motion

    @property
    @cached
    def value_shape(self) -> tuple[int | AbstractExtent, ...]:
        return self.expression.value_shape

    @property
    @cached
    def free_indices(self) -> tuple[tuple[Index, int | AbstractExtent], ...]:
        return tuple((dict(self.expression.free_indices) | dict(self.map.free_indices)).items())

    @property
    @cached
    def scalar_type(self) -> ExpressionScalarType:
        return self.expression.scalar_type

    @property
    @cached
    def domain(self) -> FieldDomain | None:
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

    @property
    @cached
    def argument_spaces(self) -> ArgumentSpaces:
        return self.expression.argument_spaces

    @override
    def _validate(self) -> None:
        from .validation import merge_indices

        if isinstance(self.map, DomainMap) and isinstance(self.expression.domain, tuple):
            _ = self.domain
        elif self.expression.domain not in (None, self.map.target):
            raise ValueError("pull-back target differs from expression domain")
        _ = merge_indices(self.expression.free_indices, self.map.free_indices)
