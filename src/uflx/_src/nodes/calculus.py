# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, final

from typing_extensions import override

from ..typing import Argument, NumericalScalarType
from .arguments import argument_leaves, argument_pairs, map_argument
from .caching import cached
from .domains import AbstractDomain, SpatialDomain, coordinate_dimension
from .expressions import AbstractExpression, BindingExpression
from .meshes import SideMap
from .scalar_types import ScalarType, numerical_type

if TYPE_CHECKING:
    from ..typing.nodes import ArgumentSpaces, Transform
    from .domains import FieldDomain
    from .forms import Function
    from .indices import AbstractExtent, Index
    from .maps import DomainMap
    from .meshes import CellMap


@final
class DirectionalDerivative(BindingExpression["Function"]):
    identifier = "uflx.DirectionalDerivative"
    is_terminal = False
    is_pointwise = False
    requires_matching_domains = False
    value_fields = ("expression", "point", "direction")
    commuting = ("expression",)
    binding_fields = ("variable",)
    scope = ("expression", "variable")
    index_fields = labels = ()
    # The variable, the point and the direction are a function and two expressions, or tuples.
    expression: AbstractExpression
    variable: Argument[Function]
    point: Argument[AbstractExpression]
    direction: Argument[AbstractExpression]

    def expand_application(
        self, arguments: tuple[Argument[AbstractExpression], ...]
    ) -> DirectionalDerivative:
        from ..algorithms.substitution import freshen
        from ..forms import apply

        fresh = freshen(self, arguments)
        return DirectionalDerivative(
            apply(fresh.expression, arguments), fresh.variable, fresh.point, fresh.direction
        )

    @property
    @cached
    def value_shape(self) -> tuple[int | AbstractExtent, ...]:
        return self.expression.value_shape

    @property
    @cached
    def free_indices(self) -> tuple[tuple[Index, int | AbstractExtent], ...]:
        from .static import free_indices
        from .structure import expression_operands

        return free_indices(*expression_operands(self))

    @property
    @cached
    def argument_spaces(self) -> ArgumentSpaces:
        return self.expression.argument_spaces

    @property
    @cached
    def scalar_type(self) -> NumericalScalarType:
        return numerical_type(self.expression.scalar_type)

    @property
    @cached
    def _field_parameters(self) -> frozenset[Function]:
        """Domain-independent variables evaluated or varied at spatial fields."""
        return frozenset(
            variable
            for values in (self.point, self.direction)
            for variable, value in argument_pairs(self.variable, values)
            if variable.domain is None and value.domain is not None
        )

    @property
    @cached
    def domain(self) -> FieldDomain | None:
        from .structure import common_operand_domain

        if len(self._field_parameters) > 0:
            return common_operand_domain(self)
        return self.expression.domain

    @override
    def _validate(self) -> None:
        from ..algorithms.occurrence import occurs
        from .validation import admissible, require_pointwise_dependence

        xs = argument_leaves(self.variable)
        if len(set(xs)) != len(xs):
            raise ValueError("derivative variables must be distinct")
        if any(occurs(x, variable.space) for x in xs for variable in xs):
            raise ValueError("derivative variable spaces must be independent of the variables")
        spaces = map_argument(lambda x: x.space, self.variable)
        admissible(spaces, self.point, pointwise_parameters=True)
        admissible(spaces, self.direction, pointwise_parameters=True)
        _ = self.domain
        if len(self._field_parameters) > 0:
            require_pointwise_dependence(self.expression, self._field_parameters)


@final
class Coordinate(AbstractExpression):
    identifier = "uflx.Coordinate"
    is_terminal = True
    is_pointwise = False
    requires_matching_domains = False
    value_fields = index_fields = labels = binding_fields = scope = commuting = ()

    _domain: SpatialDomain

    def expand_pullback(self, mapping: DomainMap | CellMap | SideMap) -> AbstractExpression | None:
        if isinstance(mapping, SideMap):
            return None
        return mapping.parameterisation

    @property
    def domain(self) -> SpatialDomain:
        return self._domain

    @property
    @cached
    def value_shape(self) -> tuple[int | AbstractExtent, ...]:
        return (coordinate_dimension(self.domain),)

    @property
    @cached
    def scalar_type(self) -> Literal["real"]:
        return ScalarType.real

    @property
    @cached
    def free_indices(self) -> tuple[()]:
        return ()

    @property
    @cached
    def argument_spaces(self) -> tuple[()]:
        return ()

    @override
    def _validate(self) -> None:
        _validate_calculus(self)


@final
class Gradient(AbstractExpression):
    identifier = "uflx.Gradient"
    is_terminal = False
    is_pointwise = False
    requires_matching_domains = False
    value_fields = commuting = ("expression",)
    index_fields = labels = binding_fields = scope = ()

    expression: AbstractExpression
    _domain: SpatialDomain

    def expand_pullback_with_operands(
        self, mapping: DomainMap | CellMap | SideMap, pull_back_operand: Transform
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
            Gradient(reference, mapping.reference_cell),
            TransformationLaw(("covariant",), 0),
            mapping,
        )

    @property
    def domain(self) -> SpatialDomain:
        return self._domain

    @property
    @cached
    def value_shape(self) -> tuple[int | AbstractExtent, ...]:
        return (*self.expression.value_shape, coordinate_dimension(self.domain))

    @property
    @cached
    def scalar_type(self) -> NumericalScalarType:
        return numerical_type(self.expression.scalar_type)

    @property
    @cached
    def free_indices(self) -> tuple[tuple[Index, int | AbstractExtent], ...]:
        return self.expression.free_indices

    @property
    @cached
    def argument_spaces(self) -> ArgumentSpaces:
        return self.expression.argument_spaces

    @override
    def _validate(self) -> None:
        _validate_calculus(self)


@final
class Divergence(AbstractExpression):
    identifier = "uflx.Divergence"
    is_terminal = False
    is_pointwise = False
    requires_matching_domains = False
    value_fields = commuting = ("expression",)
    index_fields = labels = binding_fields = scope = ()
    # The trace of the gradient over the last axis of the value shape and the axis of the gradient.

    expression: AbstractExpression
    _domain: SpatialDomain

    def expand_in_gradients(self) -> AbstractExpression:
        from ..calculus import expand_divergence

        return expand_divergence(self.expression, self.domain)

    def expand_pullback(self, mapping: DomainMap | CellMap | SideMap) -> AbstractExpression:
        from ..calculus import expand_divergence
        from ..rules.coordinates import piola_pullback

        return piola_pullback(self, mapping, expand_divergence)

    @property
    def domain(self) -> SpatialDomain:
        return self._domain

    @property
    @cached
    def value_shape(self) -> tuple[int | AbstractExtent, ...]:
        return self.expression.value_shape[:-1]

    @property
    @cached
    def scalar_type(self) -> NumericalScalarType:
        return numerical_type(self.expression.scalar_type)

    @property
    @cached
    def free_indices(self) -> tuple[tuple[Index, int | AbstractExtent], ...]:
        return self.expression.free_indices

    @property
    @cached
    def argument_spaces(self) -> ArgumentSpaces:
        return self.expression.argument_spaces

    @override
    def _validate(self) -> None:
        _validate_calculus(self)


@final
class Curl(AbstractExpression):
    identifier = "uflx.Curl"
    is_terminal = False
    is_pointwise = False
    requires_matching_domains = False
    value_fields = commuting = ("expression",)
    index_fields = labels = binding_fields = scope = ()
    # The curl of a vector field, contracted with the permutation tensor of rank n.

    expression: AbstractExpression
    _domain: SpatialDomain

    def expand_in_gradients(self) -> AbstractExpression:
        from ..calculus import expand_curl

        return expand_curl(self.expression, self.domain)

    def expand_pullback(self, mapping: DomainMap | CellMap | SideMap) -> AbstractExpression:
        from ..calculus import expand_curl
        from ..rules.coordinates import piola_pullback

        return piola_pullback(self, mapping, expand_curl)

    @property
    def domain(self) -> SpatialDomain:
        return self._domain

    @property
    @cached
    def value_shape(self) -> tuple[int | AbstractExtent, ...]:
        # The axes of the permutation tensor that the curl leaves, n - 2 of them.
        n = coordinate_dimension(self.domain)
        return (n,) * (n - 2)

    @property
    @cached
    def scalar_type(self) -> NumericalScalarType:
        return numerical_type(self.expression.scalar_type)

    @property
    @cached
    def free_indices(self) -> tuple[tuple[Index, int | AbstractExtent], ...]:
        return self.expression.free_indices

    @property
    @cached
    def argument_spaces(self) -> ArgumentSpaces:
        return self.expression.argument_spaces

    @override
    def _validate(self) -> None:
        _validate_calculus(self)


@final
class Integral(AbstractExpression):
    identifier = "uflx.Integral"
    is_terminal = False
    is_pointwise = False
    requires_matching_domains = False
    value_fields = commuting = ("expression",)
    index_fields = labels = binding_fields = scope = ()
    expression: AbstractExpression
    integration_domain: SpatialDomain

    @property
    @cached
    def value_shape(self) -> tuple[int | AbstractExtent, ...]:
        return self.expression.value_shape

    @property
    @cached
    def free_indices(self) -> tuple[tuple[Index, int | AbstractExtent], ...]:
        # Mesh integration binds its own cell index, never an integrand index.
        return self.expression.free_indices

    @property
    @cached
    def scalar_type(self) -> NumericalScalarType:
        return numerical_type(self.expression.scalar_type)

    @property
    @cached
    def domain(self) -> FieldDomain | None:
        from .meshes import Mesh

        source, region = self.expression.domain, self.integration_domain
        if source is None or source == region:
            return None
        if isinstance(region, Mesh) and source == region.ambient_domain:
            return None

        matches = 0

        def remove(domain: FieldDomain) -> FieldDomain | None:
            nonlocal matches
            if domain == region:
                matches += 1
                return None
            if isinstance(domain, tuple):
                rest = tuple(r for d in domain if (r := remove(d)) is not None)
                if len(rest) == 1:
                    return rest[0]
                return rest if len(rest) > 0 else None
            return domain

        remainder = remove(source)
        if matches > 1:
            raise ValueError("integration domain occurs more than once in the product")
        if matches == 0:
            raise ValueError("expression and domain are not a valid pair")
        return remainder

    @property
    @cached
    def argument_spaces(self) -> ArgumentSpaces:
        return self.expression.argument_spaces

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
