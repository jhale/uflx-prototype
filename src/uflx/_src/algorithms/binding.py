# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Lexical binding shared by function, index and derivative declarations."""

from __future__ import annotations

from .. import nodes
from ..nodes.expressions import BindingExpression
from ..types import Construction


def scoped_body(node: nodes.Base) -> nodes.AbstractExpression:
    """Return the body in which the node binds its names."""
    assert isinstance(node, BindingExpression)
    return node.expression


def binding_signature(node: nodes.Base) -> tuple[Construction, ...]:
    """Ordered function spaces or index extents, independent of binder labels."""
    if isinstance(node, nodes.ComponentTensor):
        # Explicit repetition extents also contribute construction dependencies.
        return node.value_shape
    names = node.bound()
    if names == ():
        return ()
    if all(isinstance(name, nodes.Function) for name in names):
        return tuple(name.space for name in names if isinstance(name, nodes.Function))

    extents = dict(scoped_body(node).free_indices)
    return tuple(
        name.space if isinstance(name, nodes.Function) else extents[name] for name in names
    )
