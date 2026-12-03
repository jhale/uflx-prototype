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
    table: AbstractIndexTable, indices: tuple[int | Index | GatheredIndex, ...]
) -> GatheredIndex:
    return GatheredIndex(table, indices)


def as_index_entry(value: IndexEntry | AbstractExpression) -> IndexEntry:
    """Read an integer input as a selector when it occurs in an index position."""
    if isinstance(value, Indexed) and isinstance(value.expression, AbstractIndexTable):
        return GatheredIndex(value.expression, value.indices)
    if isinstance(value, AbstractIndexTable) and value.shape == ():
        return GatheredIndex(value, ())
    if isinstance(value, AbstractExpression):
        raise TypeError("expected an integer array entry as a selector")
    return value
