# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

"""Basix reference cells and local topologies."""

from typing import final

import basix

from uflx.nodes import AbstractReferenceCell, AbstractTopology
from uflx.typing import Construction
from uflx_extensions.literals import table


@final
class BasixCell(AbstractReferenceCell):
    """A UFLx reference cell with Basix geometry and vertex numbering."""

    identifier = "uflx_basix.BasixCell"
    labels = ("label",)
    value_fields = index_fields = binding_fields = scope = ()

    _cell_type_value: int
    label: str | tuple[Construction, ...]

    @property
    def cell_type(self) -> basix.CellType:
        return basix.CellType(self._cell_type_value)

    @property
    def dimension(self):
        return basix.cell.geometry(self.cell_type).shape[1]

    @property
    def num_vertices(self):
        return basix.cell.geometry(self.cell_type).shape[0]

    @property
    def vertices(self):
        return table(basix.cell.geometry(self.cell_type))


@final
class BasixTopology(AbstractTopology):
    """An ordered collection of local cells with Basix reference geometry."""

    identifier = "uflx_basix.BasixTopology"
    value_fields = index_fields = labels = binding_fields = scope = ()

    _cell_types: tuple[BasixCell, ...]

    @property
    def cell_types(self) -> tuple[BasixCell, ...]:
        return self._cell_types

    def _validate(self):
        if not self.cell_types:
            raise ValueError("a topology requires at least one cell")

        if any(K.dimension != self.dimension for K in self.cell_types[1:]):
            raise ValueError("topology cells must have the same dimension")


def cell(cell_type: basix.CellType, label: str | tuple[Construction, ...] = ()) -> BasixCell:
    """Return a reference cell. Distinct labels distinguish copies of the same geometry."""
    return BasixCell(cell_type.value, label)


def create_topology(*cell_types: basix.CellType | BasixCell) -> BasixTopology:
    """Build one local slot per supplied reference cell or cell type, in order."""
    return BasixTopology(tuple(K if isinstance(K, BasixCell) else cell(K) for K in cell_types))
