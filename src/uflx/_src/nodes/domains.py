# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import final

from typing_extensions import override

from .base import Base
from .topology import AbstractCellType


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
class EuclideanSpace(AbstractCoordinateDomain):
    identifier = "uflx.EuclideanSpace"
    value_fields = index_fields = labels = binding_fields = scope = ()

    _dimension: int

    @property
    def dimension(self) -> int:
        return self._dimension

    @override
    def _validate(self) -> None:
        if type(self.dimension) is not int:
            raise TypeError("dimension must be an integer")
        if self.dimension < 0:
            raise ValueError("dimension must be nonnegative")


class AbstractReferenceCell(AbstractCoordinateDomain, AbstractCellType, ABC):
    # A cell type that is also a coordinate domain, whose vertices the core does not read.
    pass
