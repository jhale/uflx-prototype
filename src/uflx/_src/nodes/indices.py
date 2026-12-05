# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from typing import TYPE_CHECKING, final

from .base import Base

if TYPE_CHECKING:
    from ..typing.nodes import Construction


class AbstractExtent(Base):
    # An extent known only after construction, which the core compares only by equality.
    pass


@final
class Index(Base):
    identifier = "uflx.Index"
    labels = ("label",)
    value_fields = index_fields = binding_fields = scope = ()
    label: str | tuple[Construction, ...]
