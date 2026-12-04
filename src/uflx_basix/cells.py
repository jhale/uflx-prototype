# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

"""Basix reference cells and local topologies."""

from typing import final

import basix

from uflx.nodes import AbstractReferenceCell, AbstractTopology
from uflx_extensions.literals import table


@final
class BasixCell(AbstractReferenceCell):
    """A UFLx reference cell with Basix geometry and vertex numbering."""

    identifier = "uflx_basix.BasixCell"
    value_fields = index_fields = labels = binding_fields = scope = ()
    cell_type_value: int

    @property
    def cell_type(self):
        return basix.CellType(self.cell_type_value)

    @property
    def dimension(self):
        return len(basix.cell.topology(self.cell_type)) - 1

    @property
    def num_vertices(self):
        return len(basix.cell.topology(self.cell_type)[0])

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
        if not all(isinstance(K, BasixCell) for K in self.cell_types):
            raise TypeError("expected Basix reference cells")
        if any(K.dimension != self.dimension for K in self.cell_types[1:]):
            raise ValueError("topology cells must have the same dimension")


def cell(cell_type: basix.CellType) -> BasixCell:
    return BasixCell(cell_type.value)


def create_topology(*cell_types: basix.CellType | BasixCell) -> BasixTopology:
    """Build one local slot per Basix cell type or reference cell, in the order supplied."""
    cells = tuple(K if isinstance(K, BasixCell) else cell(K) for K in cell_types)
    return BasixTopology(cells)


# Keep the original factory name available to existing callers.
topology = create_topology
