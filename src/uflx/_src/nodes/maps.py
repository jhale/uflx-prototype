# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Maps between domains and pull-backs along them."""

from __future__ import annotations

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
    replace_factor,
)
from .expressions import AbstractExpression
from .topology import AbstractTopology

if TYPE_CHECKING:
    from ..typing.nodes import ArgumentSpaces
    from .domains import AbstractCoordinateDomain, FieldDomain, SpatialDomain
    from .indices import AbstractExtent, Index
    from .meshes import CellMap, SideMap


@final
class DomainMap(Base):
    identifier = "uflx.DomainMap"
    value_fields = index_fields = labels = binding_fields = scope = ()
    parameter_domain: AbstractCoordinateDomain | AbstractTopology | tuple[SpatialDomain, ...]
    parameterisation: AbstractExpression
    ambient_domain: AbstractCoordinateDomain

    @property
    @cached
    def free_indices(self) -> tuple[tuple[Index, int | AbstractExtent], ...]:
        return self.parameterisation.free_indices

    @override
    def _validate(self) -> None:
        if not is_coordinate_domain(self.ambient_domain) or not (
            isinstance(self.parameter_domain, AbstractTopology)
            or is_coordinate_domain(self.parameter_domain)
            or (
                isinstance(self.parameter_domain, tuple)
                and all(
                    isinstance(d, AbstractDomain) for d in argument_leaves(self.parameter_domain)
                )
            )
        ):
            raise TypeError("expected coordinate domains for the map")
        f = self.parameterisation
        if f.domain not in (None, self.parameter_domain):
            raise ValueError("parameterisation domain differs")
        if not is_coordinate_expression(f, self.ambient_domain):
            raise ValueError("invalid coordinate expression")
        _ = coordinate_dimension(self.parameter_domain)


@final
class PullBack(AbstractExpression):
    identifier = "uflx.PullBack"
    is_terminal = False
    is_pointwise = False
    requires_matching_domains = False
    value_fields = commuting = ("expression",)
    index_fields = labels = binding_fields = scope = ()
    expression: AbstractExpression
    map: DomainMap | SideMap | CellMap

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
        from .meshes import CellMap, SideMap

        if isinstance(self.map, CellMap):
            return self.map.reference_cell
        if isinstance(self.map, SideMap):
            return self.map.source
        target = self.expression.domain
        if isinstance(target, tuple):
            if not is_coordinate_domain(self.map.parameter_domain):
                raise ValueError("a factorwise map requires a coordinate parameter domain")
            return replace_factor(target, self.map.ambient_domain, self.map.parameter_domain)
        return self.map.parameter_domain

    @property
    @cached
    def argument_spaces(self) -> ArgumentSpaces:
        return self.expression.argument_spaces

    @override
    def _validate(self) -> None:
        from .validation import merge_indices

        target = self.map.ambient_domain if isinstance(self.map, DomainMap) else self.map.parent
        if isinstance(self.map, DomainMap) and isinstance(self.expression.domain, tuple):
            _ = self.domain
        elif self.expression.domain not in (None, target):
            raise ValueError("pull-back target differs from expression domain")
        _ = merge_indices(self.expression.free_indices, self.map.free_indices)
