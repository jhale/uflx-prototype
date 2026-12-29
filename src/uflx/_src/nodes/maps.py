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
    AbstractTopology,
    CoordinateDomain,
    ambient_dimension,
    is_coordinate_domain,
    is_coordinate_expression,
    is_coordinate_product,
    is_spatial_domain,
    replace_factor,
)
from .expressions import AbstractExpression
from .meshes import Mesh, mapped_shape

if TYPE_CHECKING:
    from .. import types
    from .indices import AbstractExtent, Index


@final
class DomainMap(Base):
    identifier = "uflx.DomainMap"

    source: CoordinateDomain | AbstractTopology | tuple[types.SpatialDomain, ...]
    parameterisation: AbstractExpression = operand()
    target: types.Argument[CoordinateDomain]

    @property
    @cached
    def free_indices(self) -> tuple[tuple[Index, int | AbstractExtent], ...]:
        return self.parameterisation.free_indices

    @override
    def _validate(self) -> None:
        if not is_coordinate_product(self.target) or not (
            isinstance(self.source, AbstractTopology)
            or is_coordinate_domain(self.source)
            or (isinstance(self.source, tuple) and is_spatial_domain(self.source))
        ):
            raise TypeError("expected coordinate domains for the map")

        f = self.parameterisation
        if f.domain not in (None, self.source):
            raise ValueError("parameterisation domain differs")

        if not is_coordinate_expression(f, self.target):
            raise ValueError("invalid coordinate expression")

        _ = ambient_dimension(self.source)


@final
class PullBack(AbstractExpression):
    identifier = "uflx.PullBack"
    is_pointwise = False
    expression: AbstractExpression = value()
    map: types.Map | Mesh = operand()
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
        if not isinstance(phi, DomainMap) or not depends(phi.parameterisation):
            from ..algorithms.reconstruction import map_values

            return map_values(self, d)

        point = domain_map(phi.source, at(phi.parameterisation), phi.target)
        target = pullback_target(f, phi)
        velocity = d(mapped_coordinates(target, phi))
        motion = pullback_motion(at(f), point, target, velocity, gradient_component)

        return pull_back(d(f), point) + motion if depends(f) else motion

    @property
    @cached
    def value_shape(self) -> tuple[int | AbstractExtent, ...]:
        if isinstance(self.map, Mesh):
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
        if isinstance(self.map, Mesh):
            return self.expression.free_indices

        return tuple((dict(self.expression.free_indices) | dict(self.map.free_indices)).items())

    @property
    @cached
    def scalar_type(self) -> scalar_types.ExpressionScalarType:
        return self.expression.scalar_type

    @property
    @cached
    def domain(self) -> types.FieldDomain | None:
        if isinstance(self.map, Mesh):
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

        if isinstance(self.map, Mesh):
            from ..maps import on_reference_cell
            from .scalar_types import numerical_type

            _ = numerical_type(self.scalar_type)
            _ = self.value_shape
            target = self.map.topology if self.inverse else self.map
            if self.expression.domain not in (None, target):
                if not self.inverse:
                    raise ValueError("reference value requires a field on the mapped mesh")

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
