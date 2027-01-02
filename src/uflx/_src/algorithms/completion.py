# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Validate rewrite signatures and preserve scalar types."""

from __future__ import annotations

from .. import nodes, types
from ..literals import complex_literal, num, zero
from ..nodes.static import free_indices


def zero_like(
    f: nodes.AbstractExpression,
    argument_spaces: tuple[types.Argument[nodes.AbstractSpace], ...],
    *others: nodes.AbstractExpression,
) -> nodes.Zero:
    if f.scalar_type == "boolean":
        raise ValueError("Boolean zero is undefined")

    return zero(
        f.value_shape,
        free_indices(f, *others),
        argument_spaces,
        f.scalar_type,
    )


def check_rewrite(
    original: nodes.AbstractExpression, replacement: nodes.AbstractExpression
) -> nodes.AbstractExpression:
    """Check a local rewrite without materialising axes that its parent may bind."""
    return check_signature(original, replacement, original.domain, original.free_indices)


def check_signature(
    original: nodes.AbstractExpression,
    replacement: nodes.AbstractExpression,
    domain: types.SpatialDomain | None,
    indices: tuple[tuple[nodes.Index, int | nodes.AbstractExtent], ...],
) -> nodes.AbstractExpression:
    """Check a local rewrite with its expected result domain and index family."""
    if (
        original.value_shape != replacement.value_shape
        or original.argument_spaces != replacement.argument_spaces
    ):
        raise ValueError("a rewrite requires matching shapes and argument spaces")

    if replacement.domain not in (None, domain):
        raise ValueError("a replacement changes domain")

    if replacement.free_indices != indices:
        _check_indices(indices, replacement.free_indices)

    return promote(original, replacement)


def _check_indices(
    expected: tuple[tuple[nodes.Index, types.Extent], ...],
    actual: tuple[tuple[nodes.Index, types.Extent], ...],
) -> None:
    if not dict(actual).items() <= dict(expected).items():
        raise ValueError("a replacement introduces an index or changes its extent")


def promote(
    original: nodes.AbstractExpression | nodes.AbstractSpace,
    replacement: nodes.AbstractExpression,
) -> nodes.AbstractExpression:
    """Match the original scalar type, allowing only real-to-complex promotion."""
    from ..arithmetic import multiply

    if original.scalar_type == replacement.scalar_type:
        return replacement

    if original.scalar_type != "complex" or replacement.scalar_type != "real":
        raise ValueError("a rewrite changes scalar type")

    if isinstance(replacement, nodes.Zero):
        return zero(
            replacement.value_shape,
            replacement.free_indices,
            replacement.argument_spaces,
            "complex",
        )

    return multiply(complex_literal(num(1), num(0)), replacement)
