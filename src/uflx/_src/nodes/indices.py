# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, final

from typing_extensions import override

from .base import Base
from .caching import cached
from .scalar_types import dtype_kind

if TYPE_CHECKING:
    from ..typing.nodes import Construction
    from .expressions import AbstractExpression


class AbstractExtent(Base):
    # An extent known only after construction, which the core compares only by equality.
    pass


@final
class Index(Base):
    identifier = "uflx.Index"
    labels = ("label",)
    value_fields = index_fields = binding_fields = scope = ()
    label: str | tuple[Construction, ...]


class AbstractIndexTable(Base, ABC):
    # A source of integer entries for GatheredIndex.
    @property
    @abstractmethod
    def extent(self) -> int | AbstractExtent | None:
        """Declared size of the axis indexed by each entry, if specified."""
        ...

    @property
    @abstractmethod
    def shape(self) -> tuple[int | AbstractExtent, ...]: ...


@final
class GatheredIndex(Base):
    identifier = "uflx.GatheredIndex"
    index_fields = ("indices",)
    value_fields = labels = binding_fields = scope = ()
    # An index read from a library table or a typed integer array input.
    table: AbstractIndexTable | AbstractExpression
    indices: tuple[int | Index | GatheredIndex, ...]

    @property
    def extent(self) -> int | AbstractExtent | None:
        return self.table.extent if isinstance(self.table, AbstractIndexTable) else None

    @property
    def table_shape(self) -> tuple[int | AbstractExtent, ...]:
        return (
            self.table.shape
            if isinstance(self.table, AbstractIndexTable)
            else self.table.value_shape
        )

    @property
    @cached
    def free_indices(self) -> tuple[tuple[Index, int | AbstractExtent], ...]:
        from .validation import entries

        return entries(self.table_shape, self.indices)

    @override
    def _validate(self) -> None:
        table = self.table
        if not isinstance(table, AbstractIndexTable) and (
            not table.is_terminal
            or table.domain is not None
            or table.free_indices != ()
            or table.argument_spaces != ()
            or table.dtype is None
            or dtype_kind(table.dtype) not in "iu"
        ):
            raise TypeError("expected an integer array input as a selector")
        _ = self.free_indices
