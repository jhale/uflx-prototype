# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, TypeVar, cast, final

from typing_extensions import override

from . import scalar_types
from .arguments import argument_leaves, argument_pairs, map_argument
from .base import Base, binding, bound_body, template, value
from .caching import cached
from .domains import (
    Domain,
    ambient_dimension,
    ambient_domain,
    coordinate_shape,
    intrinsic_dimension,
    is_spatial_domain,
    replace_factor,
)
from .expressions import AbstractExpression
from .maps import Coordinates, Inclusion, PullBack
from .scalar_types import numerical_type
from .structure import ArgumentBlock

if TYPE_CHECKING:
    from .. import types
    from .forms import Variable
    from .indices import AbstractExtent


_Metadata = TypeVar("_Metadata", bound=Base)


@final
class DirectionalDerivative(AbstractExpression):
    identifier = "uflx.DirectionalDerivative"
    is_pointwise = False
    _body: AbstractExpression = bound_body()
    _variable: types.Argument[Variable] = binding()
    point: types.Argument[AbstractExpression] = value()
    direction: types.Argument[AbstractExpression] = value()

    @property
    @cached
    def opened(self) -> types.OpenDerivative:
        from .. import types

        return types.OpenDerivative._make(self.scope_values())

    @property
    def canonical(self) -> types.OpenDerivative:
        """Inspect the stored scope. Its slots are meaningful only within this binder."""
        return template(self).opened

    @override
    def bound(self) -> tuple[Variable, ...]:
        return argument_leaves(self.opened.variable)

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
        self, variables: types.Argument[Variable]
    ) -> tuple[tuple[Variable, AbstractExpression], ...]:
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


@cached
def _numerical_scalar_type(
    e: Gradient | Divergence | Curl | Integral,
) -> scalar_types.NumericalScalarType:
    return numerical_type(e.expression.scalar_type)


@final
class Coordinate(AbstractExpression):
    identifier = "uflx.Coordinate"
    is_pointwise = False

    scalar_type = cast('Literal["real"]', "real")

    _domain: types.SpatialDomain

    def expand_pullback(self, mapping: Coordinates | Inclusion) -> AbstractExpression | None:
        from ..maps import cell_coordinates
        from ..rules.coordinates import mapped_coordinates

        if isinstance(mapping, Inclusion):
            return cell_coordinates(mapping)

        return mapped_coordinates(self.domain, mapping)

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


@final
class Gradient(AbstractExpression):
    identifier = "uflx.Gradient"
    is_pointwise = False

    expression: AbstractExpression = value()
    _domain: types.SpatialDomain
    linear_in = ((expression,),)

    scalar_type = property(_numerical_scalar_type)

    @property
    def domain(self) -> types.SpatialDomain:
        return self._domain

    @override
    def _validate(self) -> None:
        _validate_calculus(self)

    def expand_pullback(
        self, mapping: Coordinates | Inclusion
    ) -> AbstractExpression | tuple[AbstractExpression, types.TransformationLaw]:
        from ..calculus import gradient
        from ..maps import pull_back
        from ..rules.gradients import gradient_remains
        from ..transformations import covariant_piola, is_physical_cell

        if not is_physical_cell(mapping):
            return pull_back(self, mapping)

        # Differentiate composite fields in physical coordinates before transport.
        if self.expression.domain is not None and not gradient_remains(
            self.expression, self.domain
        ):
            return pull_back(self, mapping)

        reference = gradient(pull_back(self.expression, mapping), mapping.source)
        return reference, covariant_piola

    @property
    @cached
    def value_shape(self) -> tuple[int | AbstractExtent, ...]:
        return self.expression.value_shape + coordinate_shape(self.domain)


@final
class Divergence(AbstractExpression):
    identifier = "uflx.Divergence"
    # The trace of the gradient over the last axis of the value shape and the axis of the gradient.
    is_pointwise = False

    expression: AbstractExpression = value()
    _domain: types.SpatialDomain
    linear_in = ((expression,),)

    scalar_type = property(_numerical_scalar_type)

    @property
    def domain(self) -> types.SpatialDomain:
        return self._domain

    @override
    def _validate(self) -> None:
        _validate_calculus(self)

    def expand_in_gradients(self) -> AbstractExpression:
        from ..calculus import expand_divergence

        return expand_divergence(self.expression, self.domain)

    def expand_pullback(
        self, mapping: Coordinates | Inclusion
    ) -> AbstractExpression | tuple[AbstractExpression, types.TransformationLaw]:
        from ..rules.coordinates import piola_pullback

        return piola_pullback(self, mapping)

    @property
    @cached
    def value_shape(self) -> tuple[int | AbstractExtent, ...]:
        return self.expression.value_shape[:-1]


@final
class Curl(AbstractExpression):
    identifier = "uflx.Curl"
    # Intrinsic curl of a vector field in ambient coordinates.
    is_pointwise = False

    expression: AbstractExpression = value()
    _domain: types.SpatialDomain
    linear_in = ((expression,),)

    scalar_type = property(_numerical_scalar_type)

    @property
    def domain(self) -> types.SpatialDomain:
        return self._domain

    @override
    def _validate(self) -> None:
        _validate_calculus(self)

    def expand_in_gradients(self) -> AbstractExpression:
        from ..calculus import expand_curl

        if isinstance(self.domain, Domain) and self.domain.dimension < ambient_dimension(
            self.domain
        ):
            return self

        return expand_curl(self.expression, self.domain)

    def expand_pullback(
        self, mapping: Coordinates | Inclusion
    ) -> AbstractExpression | tuple[AbstractExpression, types.TransformationLaw]:
        from ..calculus import expand_curl
        from ..maps import pull_back
        from ..rules.coordinates import piola_pullback

        local = piola_pullback(self, mapping)
        if (
            isinstance(mapping, Inclusion)
            and isinstance(local, PullBack)
            and isinstance(self.domain, Domain)
            and self.domain.dimension < ambient_dimension(self.domain)
        ):
            return pull_back(expand_curl(self.expression, self.domain), mapping)

        return local

    @property
    @cached
    def value_shape(self) -> tuple[int | AbstractExtent, ...]:
        return () if intrinsic_dimension(self.domain) == 2 else (3,)


@final
class Integral(AbstractExpression):
    identifier = "uflx.Integral"
    is_pointwise = False
    expression: AbstractExpression = value()
    integration_domain: types.SpatialDomain
    linear_in = ((expression,),)

    @property
    @cached
    def value_shape(self) -> tuple[int | AbstractExtent, ...]:
        return self.expression.value_shape

    scalar_type = property(_numerical_scalar_type)

    @property
    @cached
    def domain(self) -> types.FieldDomain | None:
        source, region = self.expression.domain, self.integration_domain
        if source is None or source == region:
            return None

        if isinstance(region, Domain) and source == ambient_domain(region):
            return None

        return replace_factor(source, region, None)

    @override
    def _validate(self) -> None:
        _validate_calculus(self)


def _validate_calculus(e: Coordinate | Gradient | Divergence | Curl | Integral) -> None:
    P = e.integration_domain if isinstance(e, Integral) else e.domain
    if not is_spatial_domain(P):
        raise TypeError("spatial calculus requires a spatial domain")

    if isinstance(e, Coordinate | Integral):
        return

    f = e.expression

    if f.domain not in (None, P):
        raise ValueError("expression and domain are not a valid pair")

    if isinstance(e, Gradient):
        return

    if len(coordinate_shape(P)) != 1:
        raise ValueError("divergence and curl require vector coordinates")

    dim = ambient_dimension(P)
    if isinstance(e, Divergence) and (f.value_shape == () or f.value_shape[-1] != dim):
        raise ValueError("divergence requires a last axis in the ambient frame")

    if isinstance(e, Curl):
        if intrinsic_dimension(P) not in (2, 3) or dim not in (2, 3) or f.value_shape != (dim,):
            raise ValueError("curl requires an ambient vector on a 2D or 3D domain")

        if intrinsic_dimension(P) != dim and not isinstance(P, Domain):
            raise ValueError("surface curl requires a named domain or oriented mesh")
