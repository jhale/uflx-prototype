# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from abc import ABC, abstractmethod
from math import prod
from typing import Literal, final

from typing_extensions import override

from .base import Base
from .scalar_types import ScalarType
from .spaces import AbstractFunctionSpace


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
