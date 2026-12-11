# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from abc import ABC, abstractmethod
from math import prod
from typing import Literal, TypeAlias, final

from typing_extensions import override

from ..typing import Argument
from .base import Base
from .scalar_types import ScalarType
from .spaces import AbstractFunctionSpace
from .topology import AbstractTopology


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


FieldDomain: TypeAlias = Argument[AbstractDomain | AbstractTopology]
SpatialDomain: TypeAlias = Argument[AbstractDomain]


def dimension(domain: FieldDomain) -> int:
    if isinstance(domain, tuple):
        if len(domain) < 2:
            raise ValueError("a product domain needs at least two factors")
        return sum(dimension(d) for d in domain)
    return domain.dimension


def coordinate_dimension(domain: FieldDomain) -> int:
    if isinstance(domain, tuple):
        if len(domain) < 2:
            raise ValueError("a product domain needs at least two factors")
        return sum(coordinate_dimension(d) for d in domain)
    if isinstance(domain, AbstractTopology):
        return domain.dimension
    return domain.ambient_coordinate_domain.dimension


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
    """A real value space whose coordinate axes enumerate its scalar components."""

    identifier = "uflx.EuclideanSpace"
    value_fields = index_fields = labels = binding_fields = scope = ()

    _value_shape: tuple[int, ...]

    @property
    def value_shape(self) -> tuple[int, ...]:
        return self._value_shape

    @property
    def domain(self) -> None:
        return None

    @property
    def argument_spaces(self) -> tuple[()]:
        return ()

    @property
    def scalar_type(self) -> Literal["real"]:
        return ScalarType.real

    @property
    def dimension(self) -> int:
        return prod(self.value_shape)

    @override
    def _validate(self) -> None:
        if type(self.value_shape) is not tuple:
            raise TypeError("expected a tuple of extents")
        for axis in self.value_shape:
            if type(axis) is not int:
                raise TypeError("Euclidean space extents must be integers")
            if axis < 0:
                raise ValueError("space extents must be nonnegative")


class AbstractReferenceCell(AbstractCoordinateDomain, ABC):
    @property
    @abstractmethod
    def num_vertices(self) -> int: ...
