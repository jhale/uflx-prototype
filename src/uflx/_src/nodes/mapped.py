# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Mapped spaces and changes between reference and physical components."""

from __future__ import annotations

from typing import TYPE_CHECKING, final

from typing_extensions import override

from . import protocols, scalar_types
from .base import value
from .caching import cached
from .domains import (
    AbstractReferenceCell,
    DisjointUnion,
    Domain,
    ParametrisedDomain,
    ambient_dimension,
    intrinsic_dimension,
)
from .expressions import AbstractExpression
from .forms import Function
from .spaces import AbstractSpace, unconjugated_space

if TYPE_CHECKING:
    from .. import types
    from .indices import AbstractExtent
    from .maps import DomainMap, Inclusion


def mapped_shape(
    law: types.TransformationLaw,
    shape: tuple[int | AbstractExtent, ...],
    domain: ParametrisedDomain | Domain | AbstractReferenceCell,
    *,
    inverse_map: bool = False,
) -> tuple[int | AbstractExtent, ...]:
    """Change the trailing axis extents between reference and physical coordinates."""
    source, target = intrinsic_dimension(domain), ambient_dimension(domain)
    if inverse_map:
        source, target = target, source

    return component_shape(law, shape, source, target)


def component_shape(
    law: types.TransformationLaw,
    shape: tuple[int | AbstractExtent, ...],
    source: int | AbstractExtent,
    target: int | AbstractExtent,
) -> tuple[int | AbstractExtent, ...]:
    """Transform the trailing axes using the dimensions of the parametrised domain."""
    from ..transformations import transformation_law

    variances, _ = transformation_law(*law)
    rank = len(variances)
    if rank > 0 and shape[-rank:] != (source,) * rank:
        raise ValueError("transformed axes have the wrong extent")

    return (*shape[: len(shape) - rank], *(target,) * rank)


def mapped_representation(space: object) -> protocols.MappedFunctionSpace | None:
    """Conjugation preserves the real coordinate transformation and coefficient layout."""

    space = unconjugated_space(space)
    if isinstance(space, protocols.MappedFunctionSpace) and isinstance(
        space.domain, ParametrisedDomain
    ):
        return space

    return None


@final
class MappedSpace(AbstractSpace):
    """Transport a space to a target domain using one law for the whole field."""

    identifier = "uflx.MappedSpace"

    reference_space: AbstractSpace
    target: ParametrisedDomain | Domain | AbstractReferenceCell
    law: types.TransformationLaw

    @property
    def domain(self) -> ParametrisedDomain | Domain | AbstractReferenceCell:
        return self.target

    @property
    def scalar_type(self) -> scalar_types.NumericalScalarType:
        return self.reference_space.scalar_type

    @property
    def argument_spaces(self) -> tuple[types.Argument[AbstractSpace], ...]:
        return self.reference_space.argument_spaces

    @property
    @cached
    def value_shape(self) -> tuple[int | AbstractExtent, ...]:
        return mapped_shape(self.law, self.reference_space.value_shape, self.target)

    @override
    def _validate(self) -> None:
        domain = self.reference_space.domain
        if isinstance(self.target, Domain):
            factors = domain if isinstance(domain, tuple) else (domain,)
            if not all(
                isinstance(d, AbstractReferenceCell)
                or (isinstance(d, Domain) and d.dimension == d.geometric_dimension)
                for d in factors
            ):
                raise ValueError("Expected full-dimensional source domains or reference cells")

            if domain is None or intrinsic_dimension(domain) != self.target.dimension:
                raise ValueError("Source and target dimensions must agree")

        elif isinstance(self.target, AbstractReferenceCell):
            if not isinstance(domain, tuple) or domain != self.target.factors:
                raise ValueError("Expected the ordered factors of the reference cell")

            if self.law != ((), 0):
                raise ValueError("Identifying product coordinates preserves components")

        elif isinstance(domain, tuple):
            if any(cell.source.factors != domain for cell in self.target):
                raise ValueError("reference factors must match every reference cell in order")
        elif domain != self.target.source:
            raise ValueError("a mapped field space requires a space on the reference topology")

        if self.argument_spaces != ():
            raise ValueError("a mapped field space cannot have argument spaces")

        _ = self.value_shape


@final
class ReferenceValue(AbstractExpression):
    """Read a physical field on the reference topology with the specified component law."""

    identifier = "uflx.ReferenceValue"
    is_pointwise = False

    expression: AbstractExpression = value()
    physical_domain: ParametrisedDomain
    law: types.TransformationLaw
    linear_in = ((expression,),)

    @property
    @cached
    def coefficient_space(self) -> protocols.MappedFunctionSpace | None:
        """A function already stores reference coefficients in its own representation."""
        if isinstance(self.expression, Function):
            space = self.expression.mapped_space
            if space is not None and space.domain == self.physical_domain and space.law == self.law:
                return space

        return None

    @property
    def domain(self) -> AbstractReferenceCell | DisjointUnion:
        return self.physical_domain.source

    @property
    @cached
    def value_shape(self) -> tuple[int | AbstractExtent, ...]:
        return mapped_shape(
            self.law, self.expression.value_shape, self.physical_domain, inverse_map=True
        )

    @property
    def scalar_type(self) -> scalar_types.ExpressionScalarType:
        from ..transformations import composition

        if self.law == composition:
            return self.expression.scalar_type

        return scalar_types.numerical_type(self.expression.scalar_type)

    @override
    def _validate(self) -> None:
        domain = self.physical_domain
        if not isinstance(domain, ParametrisedDomain) or self.expression.domain not in (
            None,
            domain,
        ):
            raise ValueError("reference value requires a field on the parametrised domain")

        _ = self.value_shape


@final
class PushForward(AbstractExpression):
    """The physical field defined by a reference expression and its component law."""

    identifier = "uflx.PushForward"
    is_pointwise = False

    expression: AbstractExpression = value()
    physical_domain: ParametrisedDomain
    law: types.TransformationLaw
    linear_in = ((expression,),)

    @property
    def domain(self) -> ParametrisedDomain:
        return self.physical_domain

    @property
    @cached
    def value_shape(self) -> tuple[int | AbstractExtent, ...]:
        return mapped_shape(self.law, self.expression.value_shape, self.physical_domain)

    @property
    def scalar_type(self) -> scalar_types.NumericalScalarType:
        return scalar_types.numerical_type(self.expression.scalar_type)

    @override
    def _validate(self) -> None:
        from ..maps import on_reference_cell

        if not isinstance(self.physical_domain, ParametrisedDomain):
            raise TypeError("push_forward requires a parametrised domain")

        _ = self.value_shape
        if self.expression.domain not in (None, self.physical_domain.source):
            for cell in self.physical_domain:
                _ = on_reference_cell(self.expression, cell)

    def expand_pullback(
        self, mapping: DomainMap | Inclusion
    ) -> tuple[AbstractExpression, types.TransformationLaw] | None:
        from ..maps import on_reference_cell
        from ..transformations import is_physical_cell

        if not is_physical_cell(mapping) or mapping.target != self.physical_domain:
            return None

        return on_reference_cell(self.expression, mapping), self.law
