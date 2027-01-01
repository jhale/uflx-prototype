# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Check mathematical signatures and restore missing domains and index families."""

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


def complete_indices(
    original: nodes.AbstractExpression, replacement: nodes.AbstractExpression
) -> nodes.AbstractExpression:
    """Restore the free family of a completed result."""
    return _restore_family(original.free_indices, check_rewrite(original, replacement))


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
        raise ValueError("index completion requires matching shapes and argument spaces")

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


def complete_domain(
    domain: types.SpatialDomain | None, replacement: nodes.AbstractExpression
) -> nodes.AbstractExpression:
    """Represent a spatially constant field as the restriction of x ↦ replacement."""
    if domain is None or replacement.domain is not None or replacement.argument_spaces != ():
        return replacement

    from ..calculus import restrict
    from ..forms import operator, variable
    from ..nodes.domains import coordinate_shape
    from ..spaces import euclidean_space

    point_space = euclidean_space(*coordinate_shape(domain))
    x = variable(("uflx.constant", domain, replacement), point_space)
    return restrict(operator(replacement, x), domain)


def complete_family(
    indices: tuple[tuple[nodes.Index, int | nodes.AbstractExtent], ...],
    replacement: nodes.AbstractExpression,
) -> nodes.AbstractExpression:
    """Restore missing family axes after substitution, including unused arguments."""
    if indices != replacement.free_indices:
        _check_indices(indices, replacement.free_indices)

    return _restore_family(indices, replacement)


def _restore_family(
    indices: tuple[tuple[nodes.Index, types.Extent], ...],
    replacement: nodes.AbstractExpression,
) -> nodes.AbstractExpression:
    """Restore axes after the caller has checked the subset relation."""
    if len(indices) == len(replacement.free_indices):
        return replacement

    if isinstance(replacement, nodes.Zero):
        return zero(
            replacement.value_shape, indices, replacement.argument_spaces, replacement.scalar_type
        )

    from ..indices import derived_indices
    from ..tensors import component_tensor, repetition_axes

    # Restore the whole family in order. Appending a missing leading index
    # would transpose the result when later indices are still present.
    names, sizes = zip(*indices, strict=True)
    family = repetition_axes(replacement, names, sizes)
    values = derived_indices(
        "uflx.complete_indices", (indices, replacement), len(replacement.value_shape)
    )
    return component_tensor(replacement[values], *family, *values)[names]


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
