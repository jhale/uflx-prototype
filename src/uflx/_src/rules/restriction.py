# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Resolve the cell selected by a side restriction."""

from __future__ import annotations

from ..nodes import CellMap, DomainMap, SideMap


def side_cell(side_map: SideMap, map: DomainMap | CellMap | SideMap) -> int | None:
    """Identify a cell of the exact restriction domain."""
    if isinstance(map, CellMap) and map.parent == side_map.source:
        return map.cell_slot
    return None
