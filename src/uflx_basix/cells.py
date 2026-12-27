# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

"""Basix reference cells and local topologies."""

from typing import final

import basix

from uflx import extension
from uflx.extension import label
from uflx.types import Construction
from uflx_extensions.literals import table

_INTERVAL = basix.CellType.interval
_PRODUCT_FACTORS = {
    basix.CellType.quadrilateral: (_INTERVAL,) * 2,
    basix.CellType.hexahedron: (_INTERVAL,) * 3,
    basix.CellType.prism: (basix.CellType.triangle, _INTERVAL),
}
_PRODUCT_TYPES = {factors: kind for kind, factors in _PRODUCT_FACTORS.items()}


@final
class BasixCell(extension.AbstractReferenceCell):
    """A UFLx reference cell with Basix geometry and vertex numbering."""

    identifier = "uflx_basix.BasixCell"

    _description: int | tuple["BasixCell", ...]
    label: str | tuple[Construction, ...] = label()

    def _validate(self):
        if isinstance(self._description, tuple):
            if not all(isinstance(factor, BasixCell) for factor in self._description):
                raise TypeError("expected Basix reference cells as product factors")

            if tuple(f.cell_type for f in self._description) not in _PRODUCT_TYPES:
                raise ValueError("unsupported ordered Basix cell factors")
        elif type(self._description) is not int:
            raise TypeError("expected a Basix cell type value or a tuple of cell factors")
        elif basix.CellType(self._description) in _PRODUCT_FACTORS:
            raise ValueError("a product Basix cell is constructed from its ordered factors")

    @property
    def cell_type(self) -> basix.CellType:
        if isinstance(self._description, tuple):
            return _PRODUCT_TYPES[tuple(f.cell_type for f in self._description)]

        return basix.CellType(self._description)

    @property
    def factors(self) -> tuple["BasixCell", ...]:
        if isinstance(self._description, tuple):
            return self._description

        return ()

    @property
    def dimension(self) -> int:
        return basix.cell.geometry(self.cell_type).shape[1]

    @property
    def num_vertices(self) -> int:
        return basix.cell.geometry(self.cell_type).shape[0]

    @property
    def vertices(self):
        return table(basix.cell.geometry(self.cell_type))


@final
class BasixTopology(extension.AbstractTopology):
    """Multiple cells sharing a packed coefficient layout."""

    identifier = "uflx_basix.BasixTopology"

    _cell_types: tuple[BasixCell, ...]

    @property
    def cell_types(self) -> tuple[BasixCell, ...]:
        return self._cell_types

    def _validate(self):
        if len(self.cell_types) < 2:
            raise ValueError("a packed topology requires at least two cells")

        if any(K.dimension != self.dimension for K in self.cell_types[1:]):
            raise ValueError("topology cells must have the same dimension")


def cell(
    cell_type: basix.CellType | tuple[BasixCell, ...],
    label: str | tuple[Construction, ...] = (),
) -> BasixCell:
    """Declare a reference cell by native type or by its ordered Cartesian factors."""
    if isinstance(cell_type, tuple):
        return BasixCell(cell_type, label)

    if cell_type in _PRODUCT_FACTORS:
        return cell(tuple(cell(f) for f in _PRODUCT_FACTORS[cell_type]), label)

    return BasixCell(cell_type.value, label)


def create_topology(*cell_types: basix.CellType | BasixCell) -> BasixTopology | BasixCell:
    """Use a single cell directly, or group multiple cells in slot order."""
    if not cell_types:
        raise ValueError("a topology requires at least one cell")

    cells = tuple(K if isinstance(K, BasixCell) else cell(K) for K in cell_types)
    return cells[0] if len(cells) == 1 else BasixTopology(cells)
