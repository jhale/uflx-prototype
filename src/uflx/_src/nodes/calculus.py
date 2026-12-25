# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from abc import ABC
from typing import TYPE_CHECKING, TypeVar, final

from typing_extensions import override

from . import scalar_types
from .arguments import argument_leaves, argument_pairs, map_argument
from .base import Base, binding, template, value
from .caching import cached
from .domains import (
    coordinate_dimension,
    coordinate_shape,
    dimension,
    is_spatial_domain,
    replace_factor,
)
from .expressions import AbstractExpression, BindingExpression, Terminal
from .meshes import Mesh, SideMap, TransformationLaw
from .scalar_types import ScalarType, numerical_type
from .structure import ArgumentBlock

if TYPE_CHECKING:
    from .. import types
    from .forms import Function
    from .indices import AbstractExtent
    from .maps import DomainMap
    from .meshes import CellMap


_Metadata = TypeVar("_Metadata", bound=Base)


@final
class DirectionalDerivative(BindingExpression["Function"]):
    identifier = "uflx.DirectionalDerivative"
    is_terminal = False
    is_pointwise = False
    requires_matching_domains = False
    _body: AbstractExpression = value()
    _variable: types.Argument[Function] = binding()
    point: types.Argument[AbstractExpression] = value()
    direction: types.Argument[AbstractExpression] = value()

    @property
    @override
    @cached
    def opened(self) -> types.OpenDerivative:
        from .. import types

        return types.OpenDerivative._make(self._scope_values())

    @property
    def canonical(self) -> types.OpenDerivative:
        """Inspect the stored scope. Its slots are meaningful only within this binder."""
        return template(self).opened

    def _at_point(self, metadata: _Metadata) -> _Metadata:
        """Expose the mesh and spaces at the evaluation point of a shape derivative."""
        from ..binding.scope import evaluate_metadata

        return evaluate_metadata(metadata, dict(argument_pairs(self.opened.variable, self.point)))

    @override
    def argument_blocks(self) -> tuple[ArgumentBlock, ...]:
        spaces = self.opened.body.argument_spaces
        if spaces == ():
            return ()
        return (
            ArgumentBlock((self.scope[0],), tuple(map_argument(self._at_point, s) for s in spaces)),
        )

    @property
    @cached
    def value_shape(self) -> tuple[int | AbstractExtent, ...]:
        return self._body.value_shape

    @property
    @cached
    def scalar_type(self) -> scalar_types.NumericalScalarType:
        return numerical_type(self._body.scalar_type)

    def field_arguments(
        self, variables: types.Argument[Function]
    ) -> tuple[tuple[Function, AbstractExpression], ...]:
        """Spatial points and directions supplied to domain-independent variables."""
        return tuple(
            (variable, value)
            for values in (self.point, self.direction)
            for variable, value in argument_pairs(variables, values)
            if variable.domain is None and value.domain is not None
        )

    @property
    @cached
    def domain(self) -> types.FieldDomain | None:
        from .structure import merge_domains

        domain = self._body.domain
        if domain is not None:
            domain = map_argument(self._at_point, domain)
        fields = self.field_arguments(self._variable)
        return merge_domains(domain, *(value.domain for _, value in fields))

    @override
    def _validate(self) -> None:
        from ..binding.occurrence import occurs
        from .validation import admissible

        _ = self.value_shape
        xs = argument_leaves(self._variable)
        if len(set(xs)) != len(xs):
            raise ValueError("derivative variables must be distinct")
        if any(occurs(x, variable.space) for x in xs for variable in xs):
            raise ValueError("derivative variable spaces must be independent of the variables")
        spaces = map_argument(lambda x: x.space, self._variable)
        admissible(spaces, self.point, pointwise_parameters=True)
        admissible(spaces, self.direction, pointwise_parameters=True)
        _ = self.domain


@final
class Coordinate(Terminal):
    identifier = "uflx.Coordinate"
    scalar_type = ScalarType.real

    _domain: types.SpatialDomain

    def expand_pullback(self, mapping: DomainMap | CellMap | SideMap) -> AbstractExpression | None:
        from ..rules.coordinates import mapped_coordinates
        from .maps import DomainMap

        if isinstance(mapping, DomainMap):
            return mapped_coordinates(self.domain, mapping)
        if isinstance(mapping, SideMap):
            return None
        return mapping.parameterisation

    @property
    def domain(self) -> types.SpatialDomain:
        return self._domain

    @property
    @cached
    def value_shape(self) -> tuple[int | AbstractExtent, ...]:
        return coordinate_shape(self.domain)

    @override
    def _validate(self) -> None:
        _validate_calculus(self)


class _SpatialDerivative(AbstractExpression, ABC):
    is_terminal = False
    is_pointwise = False
    requires_matching_domains = False

    expression: AbstractExpression = value()
    _domain: types.SpatialDomain
    linear_in = ((expression,),)

    @property
    def domain(self) -> types.SpatialDomain:
        return self._domain

    @property
    @cached
    def scalar_type(self) -> scalar_types.NumericalScalarType:
        return numerical_type(self.expression.scalar_type)

    @override
    def _validate(self) -> None:
        _validate_calculus(self)


@final
class Gradient(_SpatialDerivative):
    identifier = "uflx.Gradient"

    def expand_pullback(
        self, mapping: DomainMap | CellMap | SideMap
    ) -> AbstractExpression | tuple[AbstractExpression, TransformationLaw]:
        from ..meshes import is_mesh_cell
        from ..rules.gradients import gradient_remains
        from .maps import PullBack

        if not is_mesh_cell(mapping):
            return PullBack(self, mapping)
        # Differentiate composite fields in physical coordinates before transport.
        if self.expression.domain is not None and not gradient_remains(
            self.expression, self.domain
        ):
            return PullBack(self, mapping)
        reference = Gradient(PullBack(self.expression, mapping), mapping.source)
        return reference, TransformationLaw(("covariant",), 0)

    @property
    @cached
    def value_shape(self) -> tuple[int | AbstractExtent, ...]:
        return self.expression.value_shape + coordinate_shape(self.domain)


@final
class Divergence(_SpatialDerivative):
    identifier = "uflx.Divergence"
    # The trace of the gradient over the last axis of the value shape and the axis of the gradient.

    def expand_in_gradients(self) -> AbstractExpression:
        from ..calculus import expand_divergence

        return expand_divergence(self.expression, self.domain)

    def expand_pullback(
        self, mapping: DomainMap | CellMap | SideMap
    ) -> AbstractExpression | tuple[AbstractExpression, TransformationLaw]:
        from ..rules.coordinates import piola_pullback

        return piola_pullback(self, mapping)

    @property
    @cached
    def value_shape(self) -> tuple[int | AbstractExtent, ...]:
        return self.expression.value_shape[:-1]


@final
class Curl(_SpatialDerivative):
    identifier = "uflx.Curl"
    # Intrinsic curl of a vector field in ambient coordinates.

    def expand_in_gradients(self) -> AbstractExpression:
        from ..calculus import expand_curl

        return expand_curl(self.expression, self.domain)

    def expand_pullback(
        self, mapping: DomainMap | CellMap | SideMap
    ) -> AbstractExpression | tuple[AbstractExpression, TransformationLaw]:
        from ..rules.coordinates import piola_pullback

        return piola_pullback(self, mapping)

    @property
    @cached
    def value_shape(self) -> tuple[int | AbstractExtent, ...]:
        return () if dimension(self.domain) == 2 else (3,)


@final
class Integral(AbstractExpression):
    identifier = "uflx.Integral"
    is_terminal = False
    is_pointwise = False
    requires_matching_domains = False
    expression: AbstractExpression = value()
    integration_domain: types.SpatialDomain
    linear_in = ((expression,),)

    @property
    @cached
    def value_shape(self) -> tuple[int | AbstractExtent, ...]:
        return self.expression.value_shape

    @property
    @cached
    def scalar_type(self) -> scalar_types.NumericalScalarType:
        return numerical_type(self.expression.scalar_type)

    @property
    @cached
    def domain(self) -> types.FieldDomain | None:
        from .meshes import Mesh

        source, region = self.expression.domain, self.integration_domain
        if source is None or source == region:
            return None
        if isinstance(region, Mesh) and source == region.ambient_domain:
            return None

        return replace_factor(source, region, None)

    @override
    def _validate(self) -> None:
        _validate_calculus(self)


def _validate_calculus(e: Coordinate | _SpatialDerivative | Integral) -> None:
    P = e.integration_domain if isinstance(e, Integral) else e.domain
    if not is_spatial_domain(P):
        raise TypeError("spatial calculus requires a spatial domain")
    if isinstance(e, Coordinate):
        return
    f = e.expression
    if isinstance(e, Integral):
        _ = e.domain
        return
    if f.domain not in (None, P):
        raise ValueError("expression and domain are not a valid pair")
    if isinstance(e, Gradient):
        return
    if len(coordinate_shape(P)) != 1:
        raise ValueError("divergence and curl require vector coordinates")
    dim = coordinate_dimension(P)
    if isinstance(e, Divergence) and (f.value_shape == () or f.value_shape[-1] != dim):
        raise ValueError("divergence requires a last axis in the ambient frame")
    if isinstance(e, Curl):
        if dimension(P) not in (2, 3) or dim not in (2, 3) or f.value_shape != (dim,):
            raise ValueError("curl requires an ambient vector on a 2D or 3D domain")
        if dimension(P) != dim and not isinstance(P, Mesh):
            raise ValueError("surface curl requires an oriented mesh")
