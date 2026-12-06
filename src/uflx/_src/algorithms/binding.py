# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Lexical binding shared by function, index and derivative declarations."""

from __future__ import annotations

from ..nodes import AbstractExpression, Base, Function
from ..nodes.structure import operands
from ..typing.nodes import Construction


def scoped_body_fields(node: Base) -> tuple[str, ...]:
    """Fields in the lexical scope, excluding declarations themselves."""
    return tuple(field for field in node.scope if field not in node.binding_fields)


def binding_signature(node: Base) -> tuple[Construction, ...]:
    """Ordered function spaces or index extents, independent of binder labels."""
    names = node.bound()
    if names == ():
        return ()
    if all(isinstance(name, Function) for name in names):
        return tuple(name.space for name in names if isinstance(name, Function))

    extents = {
        index: extent
        for body in operands(node, scoped_body_fields(node))
        if isinstance(body, AbstractExpression)
        for index, extent in body.free_indices
    }
    return tuple(name.space if isinstance(name, Function) else extents[name] for name in names)
