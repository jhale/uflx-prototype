# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Transport of fields and changes between reference and physical components."""

from __future__ import annotations

from typing import TYPE_CHECKING, final

from typing_extensions import override

from . import scalar_types
from .base import value
from .caching import cached
from .domains import (
    AbstractReferenceCell,
    DisjointUnion,
    Domain,
    FunctionSpace,
    ParametrisedDomain,
    ambient_dimension,
    intrinsic_dimension,
)
from .expressions import AbstractExpression
from .forms import Operator, Variable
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


def transport(space: object) -> tuple[AbstractSpace, types.TransformationLaw] | None:
    """Return the reference space and law for a direct push-forward expansion.

    Only the map w ↦ push_forward(w) identifies the field's own reference
    coefficients. An expansion containing a push-forward can also change basis.
    """
    space = unconjugated_space(space)
    if not isinstance(space, FunctionSpace) or not isinstance(space.definition, Operator):
        return None

    match space.definition.opened:
        case PushForward(Variable(space=reference) as w, _, law), (argument,) if (
            w is argument and reference.domain is not None
        ):
            return reference, law
        case _:
            return None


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
    def coefficient_space(self) -> AbstractSpace | None:
        """A function already stores reference coefficients in its own representation."""
        if not isinstance(self.expression, Variable):
            return None

        match transport(self.expression.space):
            case reference, self.law:
                return reference
            case _:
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
    physical_domain: ParametrisedDomain | Domain | AbstractReferenceCell
    law: types.TransformationLaw
    linear_in = ((expression,),)

    @property
    def domain(self) -> ParametrisedDomain | Domain | AbstractReferenceCell:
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

        source, target = self.expression.domain, self.domain
        match target:
            case Domain():
                factors = source if isinstance(source, tuple) else (source,)
                if not all(
                    isinstance(d, AbstractReferenceCell)
                    or (isinstance(d, Domain) and d.dimension == d.geometric_dimension)
                    for d in factors
                ):
                    raise ValueError("Expected full-dimensional source domains or reference cells")

                if source is None or intrinsic_dimension(source) != target.dimension:
                    raise ValueError("Source and target dimensions must agree")

            case AbstractReferenceCell():
                if not isinstance(source, tuple) or source != target.factors:
                    raise ValueError("Expected the ordered factors of the reference cell")

                if self.law != ((), 0):
                    raise ValueError("Identifying product coordinates preserves components")

            case ParametrisedDomain():
                if source not in (None, target.source):
                    for cell in target:
                        _ = on_reference_cell(self.expression, cell)

            case _:
                raise TypeError("Expected a domain or a reference cell")

        _ = self.value_shape

    def expand_pullback(
        self, mapping: DomainMap | Inclusion
    ) -> tuple[AbstractExpression, types.TransformationLaw] | None:
        from ..maps import on_reference_cell
        from ..transformations import is_physical_cell

        if not is_physical_cell(mapping) or mapping.target != self.physical_domain:
            return None

        return on_reference_cell(self.expression, mapping), self.law
