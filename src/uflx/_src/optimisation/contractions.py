# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Simplify sums over tensor indices using identities, symmetry and constant factors."""

from collections import Counter
from itertools import product
from math import prod

from .. import nodes
from ..algorithms.traversal import walk
from ..binding.locally_nameless import bind_indices
from ..binding.substitution import value_substitution
from ..literals import num
from ..nodes.static import free_indices, is_statically_nonempty_sum
from ..tensors import identity, index_sum, indexed, repetition_axes, tensor


def _sum(
    node: nodes.IndexSum,
    body: nodes.AbstractExpression,
    eliminated: tuple[nodes.Index, ...] = (),
) -> nodes.AbstractExpression:
    """Drop contracted axes and repeat over any remaining unused axes."""
    indices = node.canonical.indices
    axes = repetition_axes(body, indices, node.extents)
    remaining = tuple(a for i, a in zip(indices, axes, strict=True) if i not in eliminated)
    if remaining == ():
        return body

    return bind_indices(index_sum(body, *remaining))


def _contracted_pair(
    node: nodes.IndexSum, factors: Counter[nodes.AbstractExpression]
) -> tuple[nodes.AbstractExpression, nodes.AbstractExpression] | None:
    """Find two contracted factors up to index-independent scalar multiples."""
    bound = set(node.canonical.indices)

    def independent(x: nodes.AbstractExpression) -> bool:
        # Moving operator arguments could permute slots.
        return x.argument_spaces == () and bound.isdisjoint(dict(x.free_indices))

    pair = []

    for x, count in factors.items():
        if independent(x):
            continue

        # A shared product can encode a large power. Never expand it.
        if len(pair) + count > 2:
            return None

        while isinstance(x, nodes.Division) and independent(x.denominator):
            x = x.numerator

        pair.extend([x] * count)

    return (pair[0], pair[1]) if len(pair) == 2 else None


def _symmetric_part(
    expr: nodes.AbstractExpression, indices: tuple[nodes.Index, ...]
) -> nodes.Indexed | None:
    """Return one term of X[i,j] + X[j,i] when X is independent of i and j."""
    match expr:
        case nodes.Sum(nodes.Indexed(x, ij) as term, nodes.Indexed(y, ji)) if (
            x == y
            and ij == ji[::-1]
            and ij in (indices, indices[::-1])
            and set(indices).isdisjoint(dict(x.free_indices))
        ):
            return term

        case _:
            return None


def contract_symmetric(
    node: nodes.IndexSum, factors: Counter[nodes.AbstractExpression]
) -> nodes.AbstractExpression | None:
    """Use (X + Xᵀ) : (Y + Yᵀ) = 2 X : (Y + Yᵀ)."""
    summand, indices = node.canonical.body, node.canonical.indices
    if len(indices) != 2 or node.scalar_type != "real" or node.value_shape != ():
        return None

    pair = _contracted_pair(node, factors)
    if pair is None:
        return None

    left, right = pair
    term = _symmetric_part(left, indices)

    if term is None or _symmetric_part(right, indices) is None:
        return None

    # An empty sum must not evaluate a coefficient outside the sum.
    if not is_statically_nonempty_sum(node):
        return None

    scale = value_substitution(dict.fromkeys(pair, num(1)))(summand)
    return (num(2.0) * scale) * _sum(node, term * right)


def _integer_entry(factor: nodes.Indexed, values: dict[nodes.Index, int]) -> int:
    entry = factor.expression
    for i in factor.indices:
        assert isinstance(entry, nodes.Tensor) and isinstance(i, nodes.Index | int)
        entry = entry.entries[i if isinstance(i, int) else values[i]]

    assert isinstance(entry, nodes.Integer)
    return entry.value


def contract_constants(
    node: nodes.IndexSum, factors: Counter[nodes.AbstractExpression]
) -> nodes.AbstractExpression | None:
    """Contract the integer factors without expanding any field-dependent sums."""
    summand, indices = node.canonical.body, node.canonical.indices
    candidates = set(indices).intersection(dict(summand.free_indices))
    literals: dict[nodes.Indexed, int] = {}

    for x, count in factors.items():
        if (
            isinstance(x, nodes.Indexed)
            and isinstance(x.expression, nodes.Tensor)
            and all(isinstance(i, nodes.Index | int) for i in x.indices)
            and all(isinstance(v, nodes.Tensor | nodes.Integer) for v in walk(x.expression))
        ):
            literals[x] = count
        else:
            candidates.difference_update(dict(x.free_indices))

    if len(candidates) == 0:
        return None

    constants = {
        x: n for x, n in literals.items() if not candidates.isdisjoint(dict(x.free_indices))
    }
    bound = tuple(i for i in indices if i in candidates)
    dims = {i: n for i, n in free_indices(*constants) if isinstance(n, int)}
    axes = tuple(i for i in dims if i not in bound)

    # Avoid a larger dense table or more work than a pairwise contraction.
    # Count repeated factors too, since shared products can encode large powers.
    size = sum(prod(n for n in x.expression.value_shape if isinstance(n, int)) for x in constants)
    work = prod(dims.values()) * sum(constants.values())

    if prod(dims[i] for i in axes) > size or work > size**2:
        return None

    def build(prefix: tuple[int, ...]) -> nodes.AbstractExpression:
        if len(prefix) < len(axes):
            extent = dims[axes[len(prefix)]]
            return tensor(tuple(build((*prefix, k)) for k in range(extent)))

        total: int = 0
        for key in product(*(range(dims[i]) for i in bound)):
            values = dict(zip(axes + bound, prefix + key, strict=True))
            total += prod(_integer_entry(x, values) ** n for x, n in constants.items())

        return num(int(total))

    table = indexed(build(()), *axes)
    body = value_substitution(dict.fromkeys(constants, num(1)))(summand)

    return _sum(node, table * body, bound)


def contract_inverse(
    node: nodes.IndexSum, _factors: Counter[nodes.AbstractExpression]
) -> nodes.AbstractExpression | None:
    """Cancel KJ for a full-column-rank J. JK is a projector unless J is square."""
    body, indices = node.canonical.body, node.canonical.indices
    if len(indices) != 1 or not isinstance(body, nodes.Product):
        return None

    (k,) = indices

    for a, b in ((body.first, body.second), (body.second, body.first)):
        match a, b:
            case nodes.Indexed(nodes.Inverse(x), (i, p)), nodes.Indexed(y, (q, j)) if x == y:
                if k in dict(x.free_indices):
                    return None

                m, n = x.value_shape
                assert isinstance(n, int)

                if p == q == k and i != k and j != k:
                    return indexed(identity(n), i, j)

                if m == n and i == j == k and p != k and q != k:
                    return indexed(identity(n), q, p)

    return None


def contract_identity(
    node: nodes.IndexSum, factors: Counter[nodes.AbstractExpression]
) -> nodes.AbstractExpression | None:
    """Eliminate an identity factor by substituting its contracted index."""
    summand, indices = node.canonical.body, node.canonical.indices
    one = num(1)

    for factor in factors:
        match factor:
            case nodes.Indexed(nodes.Tensor(entries) as a, (i, j)):
                if a.value_shape != (len(entries), len(entries)) or a != identity(len(entries)):
                    continue

                if i not in indices:
                    i, j = j, i

            case nodes.Indexed(nodes.Tensor(entries), (i,)):
                # Projection of a fixed row of the identity leaves a unit vector.
                if entries.count(one) != 1 or entries.count(num(0)) != len(entries) - 1:
                    continue

                j = entries.index(one)

            case _:
                continue

        if i not in indices or not isinstance(j, nodes.Index | int):
            continue

        if i == j:
            # A diagonal entry is one everywhere. Its index can still occur elsewhere.
            body = value_substitution({factor: one})(summand)
            return _sum(node, body)

        body = value_substitution({factor: one, i: j})(summand)
        assert isinstance(body, nodes.AbstractExpression)
        return _sum(node, body, (i,))

    return None


def extract_scale(
    node: nodes.IndexSum, _factors: Counter[nodes.AbstractExpression]
) -> nodes.AbstractExpression | None:
    """Hoist a scalar independent of the bound indices of a nonempty sum."""
    body, indices = node.canonical.body, node.canonical.indices
    if not isinstance(body, nodes.Product) or not is_statically_nonempty_sum(node):
        return None

    for scale, value in ((body.first, body.second), (body.second, body.first)):
        if (
            scale.value_shape == ()
            and scale.argument_spaces == ()
            and set(indices).isdisjoint(dict(scale.free_indices))
        ):
            return scale * _sum(node, value)

    return None
