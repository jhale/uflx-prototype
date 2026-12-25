# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, TypeVar, final

from typing_extensions import override

from .base import Base
from .scalar_types import ScalarType
from .topology import AbstractTopology

if TYPE_CHECKING:
    from .. import types
    from .expressions import AbstractExpression


class AbstractDomain(Base, ABC):
    @property
    @abstractmethod
    def dimension(self) -> int: ...

    @property
    @abstractmethod
    def ambient_domain(self) -> AbstractDomain: ...

    @property
    def ambient_coordinate_domain(self) -> AbstractCoordinateDomain:
        # The first coordinate domain among the ambient domains.
        return self.ambient_domain.ambient_coordinate_domain


_D = TypeVar("_D", bound=AbstractDomain | AbstractTopology)


def replace_factor(
    domain: types.Argument[_D], factor: types.FieldDomain, replacement: types.Argument[_D] | None
) -> types.Argument[_D] | None:
    """Replace a unique factor, or remove it and unwrap singleton groups."""
    matches = 0

    def visit(part: types.Argument[_D]) -> types.Argument[_D] | None:
        nonlocal matches
        if part == factor:
            matches += 1
            return replacement
        if isinstance(part, tuple):
            children = tuple(child for d in part if (child := visit(d)) is not None)
            return children[0] if len(children) == 1 else children
        return part

    result = visit(domain)
    if matches == 0:
        raise ValueError("expression and domain are not a valid pair")
    if matches > 1:
        raise ValueError("domain occurs more than once in the product")
    return result


def dimension(domain: types.FieldDomain) -> int:
    if isinstance(domain, tuple):
        if len(domain) < 2:
            raise ValueError("a product domain needs at least two factors")
        return sum(dimension(d) for d in domain)
    return domain.dimension


def coordinate_dimension(domain: types.FieldDomain) -> int:
    if isinstance(domain, tuple):
        if len(domain) < 2:
            raise ValueError("a product domain needs at least two factors")
        return sum(coordinate_dimension(d) for d in domain)
    if isinstance(domain, AbstractTopology):
        return domain.dimension
    if not isinstance(domain, AbstractDomain):
        raise TypeError("expected a spatial domain")
    return domain.ambient_coordinate_domain.dimension


def factor_coordinate_range(domain: types.FieldDomain, factor: types.FieldDomain) -> range:
    """Locate a factor already validated as unique, including a grouped product."""
    pending = [domain]
    start = 0
    while len(pending) > 0:
        part = pending.pop()
        if part == factor:
            return range(start, start + coordinate_dimension(part))
        if isinstance(part, tuple):
            pending.extend(reversed(part))
        else:
            start += coordinate_dimension(part)
    raise ValueError("expression and domain are not a valid pair")


class AbstractCoordinateDomain(AbstractDomain, ABC):
    @property
    def ambient_domain(self) -> AbstractDomain:
        return self

    @property
    @override
    def ambient_coordinate_domain(self) -> AbstractCoordinateDomain:
        return self


@final
class EuclideanSpace(AbstractCoordinateDomain):
    """The real coordinate domain of a fixed nonnegative dimension."""

    identifier = "uflx.EuclideanSpace"
    _dimension: int

    @property
    def dimension(self) -> int:
        return self._dimension

    @override
    def _validate(self) -> None:
        if type(self.dimension) is not int:
            raise TypeError("expected an integer coordinate dimension")
        if self.dimension < 0:
            raise ValueError("coordinate dimension must be nonnegative")


def is_coordinate_product(domain: types.Argument[AbstractCoordinateDomain]) -> bool:
    if isinstance(domain, tuple):
        return len(domain) >= 2 and all(is_coordinate_product(d) for d in domain)
    return isinstance(domain, AbstractCoordinateDomain)


def is_coordinate_expression(
    expression: AbstractExpression, ambient: types.Argument[AbstractCoordinateDomain]
) -> bool:
    return (
        expression.scalar_type == ScalarType.real
        and expression.argument_spaces == ()
        and expression.value_shape == (dimension(ambient),)
    )


class AbstractReferenceCell(AbstractCoordinateDomain, ABC):
    @property
    def factors(self) -> tuple[AbstractReferenceCell, ...]:
        """Ordered Cartesian factors in reference-coordinate order."""
        return ()

    @property
    @abstractmethod
    def num_vertices(self) -> int: ...
