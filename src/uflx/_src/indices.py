# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from typing import TYPE_CHECKING

from .nodes import AbstractExpression, AbstractIndexTable, GatheredIndex, Index, Indexed
from .typing.nodes import Construction

if TYPE_CHECKING:
    from .typing.nodes import IndexEntry


def index(label: str | tuple[Construction, ...]) -> Index:
    return Index(label)


def gathered_index(
    table: AbstractIndexTable | AbstractExpression, indices: tuple[IndexEntry, ...]
) -> GatheredIndex:
    return GatheredIndex(table, indices)


def as_index_entry(value: IndexEntry | AbstractExpression) -> IndexEntry:
    """Use a scalar integer table or one of its entries as a gather selector."""
    match value:
        case int() | Index() | GatheredIndex():
            return value
        case Indexed(table, indices):
            return GatheredIndex(table, indices)
        case AbstractExpression(value_shape=()) | AbstractIndexTable(shape=()):
            return GatheredIndex(value, ())
        case _:
            raise TypeError("expected an integer array entry as a selector")
