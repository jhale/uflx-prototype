# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from . import nodes
from .types import Construction


def index(label: str | tuple[Construction, ...]) -> nodes.Index:
    return nodes.Index(label)


def derived_index(purpose: str, *dependencies: Construction) -> nodes.Index:
    """Identify an index by its purpose and ordered structural dependencies.

    Dependency order and tuple nesting matter. Structural replacement visits
    this label while the index is free. Binding replaces it with a slot.
    """
    return nodes.Index((purpose, *dependencies))


def derived_indices(
    purpose: str, operands: tuple[Construction, ...], n: int
) -> tuple[nodes.Index, ...]:
    """Identify each axis by the same operands and its position."""
    return tuple(derived_index(purpose, *operands, m) for m in range(n))
