# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Literal, final

from typing_extensions import override

from . import scalar_types
from .arguments import argument_leaves, argument_pairs, map_argument
from .base import binding, value
from .caching import cached
from .domains import AbstractDomain, coordinate_dimension, replace_factor
from .expressions import AbstractExpression, BindingExpression
from .meshes import SideMap
from .scalar_types import ScalarType, numerical_type
from .structure import ArgumentBlock

if TYPE_CHECKING:
    from .. import types
    from .forms import Function
    from .indices import AbstractExtent
    from .maps import DomainMap
    from .meshes import CellMap


@final
class DirectionalDerivative(BindingExpression["Function"]):
    identifier = "uflx.DirectionalDerivative"
    is_terminal = False
    is_pointwise = False
    requires_matching_domains = False
    expression: AbstractExpression = value()
    variable: types.Argument[Function] = binding()
    point: types.Argument[AbstractExpression] = value()
    direction: types.Argument[AbstractExpression] = value()

    @override
    def argument_blocks(self) -> tuple[ArgumentBlock, ...]:
        return self.arguments_from(self.scope[0])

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
    def field_arguments(self) -> tuple[tuple[Function, AbstractExpression], ...]:
        """Spatial points and directions supplied to domain-independent variables."""
        return tuple(
            (variable, value)
            for values in (self.point, self.direction)
            for variable, value in argument_pairs(self.variable, values)
            if variable.domain is None and value.domain is not None
        )

    @property
    @cached
    def domain(self) -> types.FieldDomain | None:
        from .structure import common_domain

        return common_domain(self.expression, *(value for _, value in self.field_arguments))

    @override
    def _validate(self) -> None:
        from ..algorithms.occurrence import occurs
        from .validation import admissible

        xs = argument_leaves(self.variable)
        if len(set(xs)) != len(xs):
            raise ValueError("derivative variables must be distinct")
        if any(occurs(x, variable.space) for x in xs for variable in xs):
            raise ValueError("derivative variable spaces must be independent of the variables")
        spaces = map_argument(lambda x: x.space, self.variable)
        admissible(spaces, self.point, pointwise_parameters=True)
        admissible(spaces, self.direction, pointwise_parameters=True)
        _ = self.domain


@final
class Coordinate(AbstractExpression):
    identifier = "uflx.Coordinate"
    is_terminal = True
    is_pointwise = False
    requires_matching_domains = False

    _domain: types.SpatialDomain

    def expand_pullback(
        self,
        mapping: DomainMap | CellMap | SideMap,
        _pull_back_operand: Callable[[AbstractExpression], AbstractExpression],
    ) -> AbstractExpression | None:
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
        return (coordinate_dimension(self.domain),)

    @property
    @cached
    def scalar_type(self) -> Literal["real"]:
        return ScalarType.real

    @override
    def _validate(self) -> None:
        _validate_calculus(self)


@final
class Gradient(AbstractExpression):
    identifier = "uflx.Gradient"
    is_terminal = False
    is_pointwise = False
    requires_matching_domains = False

    expression: AbstractExpression = value()
    _domain: types.SpatialDomain
    linear_in = ((expression,),)

    def expand_pullback(
        self,
        mapping: DomainMap | CellMap | SideMap,
        pull_back_operand: Callable[[AbstractExpression], AbstractExpression],
    ) -> AbstractExpression:
        from ..algorithms.rewriting import zero_like
        from ..meshes import is_mesh_cell
        from ..rules.coordinates import transformed
        from .maps import PullBack
        from .meshes import TransformationLaw

        if not is_mesh_cell(mapping):
            return PullBack(self, mapping)
        reference = pull_back_operand(self.expression)
        if reference.domain is None:
            return zero_like(self, self.argument_spaces)
        return transformed(
            Gradient(reference, mapping.source),
            TransformationLaw(("covariant",), 0),
            mapping,
        )

    @property
    def domain(self) -> types.SpatialDomain:
        return self._domain

    @property
    @cached
    def value_shape(self) -> tuple[int | AbstractExtent, ...]:
        return (*self.expression.value_shape, coordinate_dimension(self.domain))

    @property
    @cached
    def scalar_type(self) -> scalar_types.NumericalScalarType:
        return numerical_type(self.expression.scalar_type)

    @override
    def _validate(self) -> None:
        _validate_calculus(self)


@final
class Divergence(AbstractExpression):
    identifier = "uflx.Divergence"
    is_terminal = False
    is_pointwise = False
    requires_matching_domains = False
    # The trace of the gradient over the last axis of the value shape and the axis of the gradient.

    expression: AbstractExpression = value()
    _domain: types.SpatialDomain
    linear_in = ((expression,),)

    def expand_in_gradients(self) -> AbstractExpression:
        from ..calculus import expand_divergence

        return expand_divergence(self.expression, self.domain)

    def expand_pullback(
        self,
        mapping: DomainMap | CellMap | SideMap,
        _pull_back_operand: Callable[[AbstractExpression], AbstractExpression],
    ) -> AbstractExpression:
        from ..calculus import expand_divergence
        from ..rules.coordinates import piola_pullback

        return piola_pullback(self, mapping, expand_divergence)

    @property
    def domain(self) -> types.SpatialDomain:
        return self._domain

    @property
    @cached
    def value_shape(self) -> tuple[int | AbstractExtent, ...]:
        return self.expression.value_shape[:-1]

    @property
    @cached
    def scalar_type(self) -> scalar_types.NumericalScalarType:
        return numerical_type(self.expression.scalar_type)

    @override
    def _validate(self) -> None:
        _validate_calculus(self)


@final
class Curl(AbstractExpression):
    identifier = "uflx.Curl"
    is_terminal = False
    is_pointwise = False
    requires_matching_domains = False
    # The curl of a vector field, contracted with the permutation tensor of rank n.

    expression: AbstractExpression = value()
    _domain: types.SpatialDomain
    linear_in = ((expression,),)

    def expand_in_gradients(self) -> AbstractExpression:
        from ..calculus import expand_curl

        return expand_curl(self.expression, self.domain)

    def expand_pullback(
        self,
        mapping: DomainMap | CellMap | SideMap,
        _pull_back_operand: Callable[[AbstractExpression], AbstractExpression],
    ) -> AbstractExpression:
        from ..calculus import expand_curl
        from ..rules.coordinates import piola_pullback

        return piola_pullback(self, mapping, expand_curl)

    @property
    def domain(self) -> types.SpatialDomain:
        return self._domain

    @property
    @cached
    def value_shape(self) -> tuple[int | AbstractExtent, ...]:
        # The axes of the permutation tensor that the curl leaves, n - 2 of them.
        n = coordinate_dimension(self.domain)
        return (n,) * (n - 2)

    @property
    @cached
    def scalar_type(self) -> scalar_types.NumericalScalarType:
        return numerical_type(self.expression.scalar_type)

    @override
    def _validate(self) -> None:
        _validate_calculus(self)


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


def _validate_calculus(e: Coordinate | Gradient | Divergence | Curl | Integral) -> None:
    P = e.integration_domain if isinstance(e, Integral) else e.domain
    if isinstance(P, tuple) and any(not isinstance(d, AbstractDomain) for d in argument_leaves(P)):
        raise TypeError("spatial calculus requires domains for all product factors")
    if isinstance(e, Coordinate):
        _ = coordinate_dimension(P)
        return
    f = e.expression
    if isinstance(e, Integral):
        _ = e.domain
    elif f.domain not in (None, P):
        raise ValueError("expression and domain are not a valid pair")
    dim = coordinate_dimension(P)
    if isinstance(e, Divergence) and (f.value_shape == () or f.value_shape[-1] != dim):
        raise ValueError("divergence requires a last axis in the ambient frame")
    if isinstance(e, Curl) and (dim not in (2, 3) or f.value_shape != (dim,)):
        raise ValueError("curl requires a vector in dimension two or three")
