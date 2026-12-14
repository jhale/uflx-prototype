# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from itertools import product
from math import prod
from typing import TYPE_CHECKING, TypeVar, final

from typing_extensions import override

from . import scalar_types
from .base import Base
from .caching import cached
from .scalar_types import ScalarType, numerical_type
from .spaces import AbstractFunctionSpace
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
    ambient = domain.ambient_coordinate_domain
    if not is_coordinate_domain(ambient):
        raise TypeError("expected a real coordinate domain")
    return ambient.dimension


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
class EuclideanSpace(AbstractCoordinateDomain, AbstractFunctionSpace):
    """A fixed-shape value space, usable as a coordinate domain over real scalars."""

    identifier = "uflx.EuclideanSpace"
    domain, argument_spaces = None, ()

    _value_shape: tuple[int, ...]
    _scalar_type: scalar_types.NumericalScalarType

    @property
    def value_shape(self) -> tuple[int, ...]:
        return self._value_shape

    @property
    def scalar_type(self) -> scalar_types.NumericalScalarType:
        return self._scalar_type

    @property
    def dimension(self) -> int:
        return prod(self.value_shape)

    @property
    def coefficient_shape(self) -> tuple[int, ...]:
        return self.value_shape

    @property
    @cached
    def basis(self) -> AbstractExpression:
        """Unit tensors in row-major coefficient order."""
        from ..tensors import value_basis

        return value_basis(self)

    def independent_components(self) -> Iterator[tuple[int, ...]]:
        """Value entries in coefficient order."""
        return product(*(range(n) for n in self.value_shape))

    def component_index(self, component: tuple[int, ...]) -> int:
        """Return the row-major coefficient index of a tensor entry."""
        index = 0
        for i, size in zip(component, self.value_shape, strict=True):
            if not 0 <= i < size:
                raise IndexError("component outside the value shape")
            index = index * size + i
        return index

    def with_scalar_type(self, scalar_type: scalar_types.NumericalScalarType) -> EuclideanSpace:
        return EuclideanSpace(self.value_shape, scalar_type)

    @override
    def _validate(self) -> None:
        _ = numerical_type(self.scalar_type)
        if type(self.value_shape) is not tuple:
            raise TypeError("expected a tuple of extents")
        for axis in self.value_shape:
            if type(axis) is not int:
                raise TypeError("Euclidean space extents must be integers")
            if axis < 0:
                raise ValueError("space extents must be nonnegative")


def is_coordinate_domain(domain: object) -> bool:
    return isinstance(domain, AbstractCoordinateDomain) and (
        not isinstance(domain, EuclideanSpace) or domain.scalar_type == ScalarType.real
    )


def is_coordinate_product(domain: types.Argument[AbstractCoordinateDomain]) -> bool:
    if isinstance(domain, tuple):
        return len(domain) >= 2 and all(is_coordinate_product(d) for d in domain)
    return is_coordinate_domain(domain)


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
