# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Simplify sums over tensor indices using identities, symmetry and constant factors."""

from collections import Counter
from collections.abc import Generator
from functools import reduce
from itertools import product
from math import prod
from operator import mul
from typing import TypeGuard

from .. import nodes, types
from ..algorithms.scheduler import resolve
from ..algorithms.traversal import contains_operation, walk
from ..binding.locally_nameless import bind_indices
from ..binding.scope import open_scope
from ..binding.substitution import value_substitution
from ..literals import num
from ..nodes.static import free_indices, is_statically_nonempty_sum
from ..nodes.validation import index_entry_free_indices
from ..tensors import identity, index_sum, indexed, tensor


def _sum(
    node: nodes.IndexSum,
    body: nodes.AbstractExpression,
    eliminated: tuple[nodes.Index, ...] = (),
) -> nodes.AbstractExpression:
    """Drop contracted axes and repeat over any remaining unused axes."""
    remaining = tuple((i, n) for i, n in node.canonical.axes if i not in eliminated)
    if remaining == ():
        return body

    return bind_indices(index_sum(body, *remaining))


def _support(
    i: nodes.Index, factors: Counter[nodes.AbstractExpression]
) -> tuple[nodes.AbstractExpression, ...]:
    """Distinct factors that depend on i, including through indirect selectors."""
    return tuple(x for x in factors if i in dict(x.free_indices))


def _independent(x: nodes.AbstractExpression, bound: set[nodes.Index]) -> bool:
    """Only scalars without operator slots can move freely through a product."""
    return (
        x.value_shape == () and x.argument_spaces == () and bound.isdisjoint(dict(x.free_indices))
    )


def _contracted_pair(
    node: nodes.IndexSum, factors: Counter[nodes.AbstractExpression]
) -> tuple[nodes.AbstractExpression, nodes.AbstractExpression] | None:
    """Find two contracted factors up to index-independent scalar multiples."""
    bound = set(node.canonical.indices)

    pair = []

    for x, count in factors.items():
        if _independent(x, bound):
            continue

        # A shared product can encode a large power. Never expand it.
        if len(pair) + count > 2:
            return None

        while isinstance(x, nodes.Division) and _independent(x.denominator, bound):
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


def _integer_table(x: nodes.AbstractExpression) -> TypeGuard[nodes.Indexed]:
    return (
        isinstance(x, nodes.Indexed)
        and isinstance(x.expression, nodes.Tensor)
        and all(isinstance(i, nodes.Index | int) for i in x.indices)
        and all(isinstance(v, nodes.Tensor | nodes.Integer) for v in walk(x.expression))
    )


def contract_constants(
    node: nodes.IndexSum, factors: Counter[nodes.AbstractExpression]
) -> nodes.AbstractExpression | None:
    """Sum indices together exactly when they touch the same integer factors."""
    literals = {x: n for x, n in factors.items() if _integer_table(x)}
    if len(literals) == 0:
        return None

    groups: dict[tuple[nodes.AbstractExpression, ...], list[nodes.Index]] = {}
    for i in node.canonical.indices:
        support = _support(i, factors)
        if all(x in literals for x in support):
            groups.setdefault(support, []).append(i)

    for entries, indices in groups.items():
        constants = {x: n for x, n in literals.items() if x in entries}
        bound = tuple(indices)
        table = _constant_table(constants, bound)
        if table is not None:
            body = value_substitution(dict.fromkeys(constants, num(1)))(node.canonical.body)
            return _sum(node, table * body, bound)

    return None


def _constant_table(
    constants: dict[nodes.Indexed, int], bound: tuple[nodes.Index, ...]
) -> nodes.AbstractExpression | None:
    """Evaluate a small integer contraction, retaining its free axes."""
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

    return indexed(build(()), *axes)


def _apply_delta(
    body: nodes.AbstractExpression,
    indices: tuple[nodes.Index, ...],
    i: types.IndexEntry,
    j: types.IndexEntry,
    *entries: nodes.Indexed,
) -> tuple[nodes.AbstractExpression, tuple[nodes.Index, ...]] | None:
    """Apply δᵢⱼ to a product. A diagonal entry leaves its summation range intact."""
    if i not in indices:
        i, j = j, i

    replacements = dict.fromkeys(entries, num(1))
    if i == j:
        if entries != ():
            body = value_substitution(replacements)(body)

        return body, ()

    if isinstance(i, nodes.Index) and i in indices and isinstance(j, nodes.Index | int):
        result = value_substitution({**replacements, i: j})(body)
        assert isinstance(result, nodes.AbstractExpression)
        return result, (i,)

    return None


def _inverse_delta(
    a: nodes.Indexed, b: nodes.Indexed, k: nodes.Index
) -> tuple[int, types.IndexEntry, types.IndexEntry] | None:
    """KJ is the identity for full-column-rank J. JK may be a projector."""
    for left, right in ((a, b), (b, a)):
        match left, right:
            case nodes.Indexed(nodes.Inverse(x), (i, p)), nodes.Indexed(y, (q, j)) if x == y:
                if x.argument_spaces != () or k in dict(x.free_indices):
                    return None

                m, n = x.value_shape
                assert isinstance(n, int)

                if p == q == k:
                    outer = i, j
                elif m == n and i == j == k:
                    outer = q, p
                else:
                    continue

                # Even an indirect selector such as row[k] varies with k.
                if k not in dict(index_entry_free_indices((n, n), outer)):
                    return n, *outer

    return None


def _expose_pair(
    view: types.OpenAxes, k: nodes.Index
) -> tuple[nodes.Indexed, nodes.Indexed, types.OpenAxes] | None:
    """Remove two k-dependent entries, preserving the order of the remaining factors."""
    axes = [axis for axis in view.axes if axis[0] != k]
    pending = [view.body]
    pair: list[nodes.Indexed] = []
    rest = []

    while len(pending) > 0:
        x = pending.pop()
        if k not in dict(x.free_indices):
            rest.append(x)
        elif isinstance(x, nodes.Product):
            pending.extend((x.second, x.first))
        elif isinstance(x, nodes.IndexSum) and is_statically_nonempty_sum(x):
            inner = open_scope(x)
            axes.extend(inner.axes)
            pending.append(inner.body)
        elif isinstance(x, nodes.Indexed) and len(pair) < 2:
            pair.append(x)
        else:
            return None

    if len(pair) != 2:
        return None

    body = reduce(mul, rest) if len(rest) > 0 else num(1)
    return pair[0], pair[1], types.OpenAxes(body, tuple(axes))


def _cancel_inverse(
    node: nodes.IndexSum, k: nodes.Index, nested: bool
) -> nodes.AbstractExpression | None:
    view = node.canonical
    if nested:
        # Distinct summation scopes may reuse the same canonical slot.
        k = node.opened.indices[view.indices.index(k)]
        view = node.opened

    pair = _expose_pair(view, k)
    if pair is None:
        return None

    a, b, rest = pair
    delta = _inverse_delta(a, b, k)
    if delta is None:
        return None

    n, i, j = delta
    result = _apply_delta(rest.body, rest.indices, i, j)
    if result is None:
        entry = indexed(identity(n), i, j)
        body = entry if rest.body is num(1) else entry * rest.body
        eliminated = ()
    else:
        body, eliminated = result

    if nested:
        return index_sum(body, *(axis for axis in rest.axes if axis[0] not in eliminated))

    return _sum(node, body, (k, *eliminated))


def contract_inverse(
    node: nodes.IndexSum, factors: Counter[nodes.AbstractExpression]
) -> nodes.AbstractExpression | None:
    """Open scopes only for a potential inverse contraction."""
    if not any(
        (isinstance(x, nodes.Indexed) and isinstance(x.expression, nodes.Inverse))
        or (isinstance(x, nodes.IndexSum) and contains_operation(x, nodes.Inverse))
        for x in factors
    ):
        return None

    for k in node.canonical.indices:
        support = _support(k, factors)
        if len(support) != 2 or any(factors[x] != 1 for x in support):
            continue

        nested = any(isinstance(x, nodes.IndexSum) for x in support)
        result = _cancel_inverse(node, k, nested)
        if result is not None:
            return result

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

            case nodes.Indexed(nodes.Tensor(entries), (i,)):
                # Projection of a fixed row of the identity leaves a unit vector.
                if entries.count(one) != 1 or entries.count(num(0)) != len(entries) - 1:
                    continue

                j = entries.index(one)

            case _:
                continue

        result = _apply_delta(summand, indices, i, j, factor)
        if result is not None:
            body, eliminated = result
            return _sum(node, body, eliminated)

    return None


def _separate_axes(
    bound: set[nodes.Index], factors: Counter[nodes.AbstractExpression]
) -> set[nodes.Index]:
    """Find the axes connected to the first factor through shared summation indices."""
    axes: set[nodes.Index] = set()
    pending = [next(iter(factors))]
    while len(pending) > 0:
        x = pending.pop()
        for i, _ in x.free_indices:
            if i in bound and i not in axes:
                axes.add(i)
                if axes == bound:
                    return axes

                pending.extend(_support(i, factors))

    return axes


def separate_sum(
    node: nodes.IndexSum, factors: Counter[nodes.AbstractExpression]
) -> nodes.AbstractExpression | None:
    """Separate independent products of sums, including factors with no bound axes."""
    body = node.canonical.body
    if not isinstance(body, nodes.Product) or not is_statically_nonempty_sum(node):
        return None

    bound = set(node.canonical.indices)
    left = {x for x in factors if _independent(x, bound)}
    axes: set[nodes.Index] = set()
    if len(left) == 0:
        # Regrouping operator factors could silently permute equal argument slots.
        if len(bound) < 2 or node.argument_spaces != ():
            return None

        axes = _separate_axes(bound, factors)
        if axes == bound or len(axes) == 0:
            return None

        left = {x for x in factors if not axes.isdisjoint(dict(x.free_indices))}

    a, b = _partition_product(body, left)
    return _sum(node, a, tuple(bound - axes)) * _sum(node, b, tuple(axes))


def _partition_product(
    body: nodes.AbstractExpression, left: set[nodes.AbstractExpression]
) -> tuple[nodes.AbstractExpression, nodes.AbstractExpression]:
    """Split at product leaves without expanding shared powers or entering other expressions."""
    one = num(1)
    done: dict[
        nodes.AbstractExpression, tuple[nodes.AbstractExpression, nodes.AbstractExpression]
    ] = {}

    def combine(
        a: nodes.AbstractExpression, b: nodes.AbstractExpression
    ) -> nodes.AbstractExpression:
        return b if a is one else a if b is one else a * b

    def split(
        x: nodes.AbstractExpression,
    ) -> Generator[
        nodes.AbstractExpression, None, tuple[nodes.AbstractExpression, nodes.AbstractExpression]
    ]:
        if isinstance(x, nodes.Product):
            yield x.first
            yield x.second
            a, u = done[x.first]
            b, v = done[x.second]
            return combine(a, b), combine(u, v)

        return (x, one) if x in left else (one, x)

    return resolve(body, split, done)
