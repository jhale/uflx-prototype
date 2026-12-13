# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from typing import TYPE_CHECKING, Self

from . import protocols
from .base import Base

if TYPE_CHECKING:
    from .meshes import CellMap


class AbstractTopology(Base, ABC):
    # A fixed local cell configuration, without physical coordinates.
    @property
    def topology(self) -> Self:
        return self

    @property
    @abstractmethod
    def cell_types(self) -> tuple[protocols.CellType, ...]: ...

    @property
    def dimension(self) -> int:
        return self.cell_types[0].dimension

    def __getitem__(self, cell_slot: int) -> CellMap:
        from ..meshes import cell_map

        return cell_map(self, cell_slot)

    def __iter__(self) -> Iterator[CellMap]:
        for slot in range(len(self.cell_types)):
            yield self[slot]
