# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Contract the one-hot component selectors of a blocked vector basis during tracing."""

from dataclasses import dataclass
from functools import reduce
from operator import add

import jax
import jax.numpy as jnp

from uflx._src.algorithms.simplification import symmetric_contraction_operands
from uflx.nodes import ComponentTensor, Gradient, Indexed, Product, Sum


@dataclass(frozen=True)
class ComponentSelector:
    """The value mask of a blocked basis and its active index for a vector block."""

    mask: jax.Array
    component: jax.Array | None


@dataclass(frozen=True)
class SelectedRow:
    """A rank-two tensor with one active row (or column after reindexing)."""

    axis: int
    component: jax.Array
    values: jax.Array


def _selected_terms(expr, slots, indices, bindings, read):
    """Trace a linear combination of selected rows over two contraction indices."""
    if (
        expr in bindings
        or expr.scalar_type != "real"
        or set(dict(expr.free_indices)) != set(indices)
    ):
        return None
    if isinstance(expr, Sum):
        left = yield from _selected_terms(expr.first, slots, indices, bindings, read)
        if left is not None:
            right = yield from _selected_terms(expr.second, slots, indices, bindings, read)
            if right is not None:
                return left + right
    elif isinstance(expr, Product):
        split = len(expr.first.argument_spaces)
        for scale, operand, scale_slots, operand_slots in (
            (expr.first, expr.second, slots[:split], slots[split:]),
            (expr.second, expr.first, slots[split:], slots[:split]),
        ):
            if not scale.free_indices and not scale.value_shape:
                terms = yield from _selected_terms(operand, operand_slots, indices, bindings, read)
                if terms is not None:
                    factor = yield read(scale, scale_slots)
                    return [SelectedRow(t.axis, t.component, factor * t.values) for t in terms]
    elif (
        isinstance(expr, Indexed)
        and isinstance(expr.expression, (ComponentTensor, Gradient))
        and expr.expression not in bindings
        and not expr.expression.free_indices
        and len(expr.indices) == 2
        and set(expr.indices) == set(indices)
    ):
        row = yield from _selected_row(expr.expression, slots, read)
        if row is not None:
            axis = indices.index(expr.indices[row.axis])
            return [SelectedRow(axis, row.component, row.values)]
    return None


def _selected_row(expr, slots, read):
    row = yield read(expr, slots, separate_components=True)
    if isinstance(row, SelectedRow):
        return row
    if isinstance(row, tuple):
        basis, values = row
        if (
            isinstance(basis, ComponentSelector)
            and basis.component is not None
            and values.ndim == 1
        ):
            return SelectedRow(0, basis.component, values)
    return None


def _contract_rows(left, right):
    if left.axis == right.axis:
        dot = jnp.dot(left.values, right.values, precision=jax.lax.Precision.HIGHEST)
        return (left.component == right.component) * dot
    return left.values[right.component] * right.values[left.component]


def contract_sum(node, bindings, read, arguments):
    """Eliminate selected indices in a trace or a full rank-two contraction."""
    body, indices = node.expression, node.indices
    if body in bindings or body.scalar_type != "real":
        return None

    if (
        len(indices) == 1
        and isinstance(body, Indexed)
        and body.indices == indices * 2
        and isinstance(body.expression, (ComponentTensor, Gradient))
        and body.expression not in bindings
        and not body.expression.free_indices
    ):
        row = yield from _selected_row(body.expression, arguments, read)
        if row is not None:
            return row.values[row.component]

    if len(indices) == 2 and isinstance(body, Product):
        split = len(body.first.argument_spaces)
        symmetric = symmetric_contraction_operands(node, bindings)
        scale, first, second = symmetric or (1, body.first, body.second)
        left = yield from _selected_terms(first, arguments[:split], indices, bindings, read)
        if left is not None:
            right = yield from _selected_terms(second, arguments[split:], indices, bindings, read)
            if right is not None:
                terms = (_contract_rows(a, b) for a in left for b in right)
                return scale * reduce(add, terms)
    return None
