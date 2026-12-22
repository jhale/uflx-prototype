# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Type compatibility and completion of expression rewrites."""

from __future__ import annotations

from collections.abc import Callable

from .. import nodes, types
from ..nodes.static import free_indices
from .traversal import value_rewriter


def zero_like(
    f: nodes.AbstractExpression,
    argument_spaces: tuple[types.Argument[nodes.AbstractFunctionSpace], ...],
    *others: nodes.AbstractExpression,
) -> nodes.Zero:
    if f.scalar_type == "boolean":
        raise ValueError("Boolean zero is undefined")

    return nodes.Zero(
        f.value_shape,
        free_indices(f, *others),
        argument_spaces,
        f.scalar_type,
    )


def complete_indices(
    original: nodes.AbstractExpression, replacement: nodes.AbstractExpression
) -> nodes.AbstractExpression:
    """Restore a rewrite's lost family indices, rejecting incompatible signatures.

    Promote real replacements into the original complex arithmetic before
    restoring indices. Call before rebuilding a parent that binds an index.
    """
    return complete_rewrite(original, replacement, original.domain, original.free_indices)


def complete_rewrite(
    original: nodes.AbstractExpression,
    replacement: nodes.AbstractExpression,
    domain: types.FieldDomain | None,
    indices: tuple[tuple[nodes.Index, int | nodes.AbstractExtent], ...],
) -> nodes.AbstractExpression:
    """Check a local rewrite with its expected result domain and index family."""
    if (
        original.value_shape != replacement.value_shape
        or original.argument_spaces != replacement.argument_spaces
    ):
        raise ValueError("index completion requires matching shapes and argument spaces")
    if replacement.domain not in (None, domain):
        raise ValueError("a replacement changes domain")

    return complete_family(indices, promote(original, replacement))


def complete_family(
    indices: tuple[tuple[nodes.Index, int | nodes.AbstractExtent], ...],
    replacement: nodes.AbstractExpression,
) -> nodes.AbstractExpression:
    """Restore missing family axes after substitution, including unused arguments."""
    expected, actual = dict(indices), dict(replacement.free_indices)
    if not actual.items() <= expected.items():
        raise ValueError("a replacement introduces an index or changes its extent")
    if actual.keys() == expected.keys():
        return replacement

    if isinstance(replacement, nodes.Zero):
        return nodes.Zero(
            replacement.value_shape, indices, replacement.argument_spaces, replacement.scalar_type
        )

    from ..tensors import broadcast_to, component_tensor, indexed
    from .names import derived_indices

    # SH06. Selecting a repeated value preserves an index without introducing a sum.
    for i, n in indices:
        if i in actual:
            continue

        axes = derived_indices(
            "uflx.complete_indices", (indices, replacement, i), len(replacement.value_shape)
        )
        repeated = broadcast_to(replacement, (n, *replacement.value_shape))
        selected = indexed(repeated, (i, *axes))
        replacement = component_tensor(selected, axes)

    return replacement


def promote(
    original: nodes.AbstractExpression | nodes.AbstractFunctionSpace,
    replacement: nodes.AbstractExpression,
) -> nodes.AbstractExpression:
    """Match the original scalar type, allowing only real-to-complex promotion."""
    from ..arithmetic import multiply

    if original.scalar_type == replacement.scalar_type:
        return replacement
    if (
        original.scalar_type != types.ScalarType.complex
        or replacement.scalar_type != types.ScalarType.real
    ):
        raise ValueError("a rewrite changes scalar type")

    if isinstance(replacement, nodes.Zero):
        return nodes.Zero(
            replacement.value_shape,
            replacement.free_indices,
            replacement.argument_spaces,
            types.ScalarType.complex,
        )
    return multiply(nodes.Complex(nodes.Integer(1), nodes.Integer(0)), replacement)


def rewrite(
    f: nodes.AbstractExpression,
    rule: Callable[[nodes.AbstractExpression], nodes.AbstractExpression],
) -> nodes.AbstractExpression:
    """SH19-SH21. Visit operands, then complete and visit replacements.

    Check compatibility, restore missing indices and visit new expressions
    with the same rule. Returning the rebuilt node ends that visit. Cyclic
    requests raise ValueError. Use bottom_up to accept replacements as supplied.
    """
    return value_rewriter(rule, complete_indices)(f)
