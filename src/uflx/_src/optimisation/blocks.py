# SPDX-License-Identifier: MIT
"""Extract array blocks and combine linear sums over shared axes."""

from functools import cache, reduce
from itertools import product
from operator import mul

from .. import nodes, types
from ..algorithms.completion import zero_like
from ..algorithms.reconstruction import map_values
from ..binding.substitution import value_substitution
from ..indices import derived_indices
from ..linearity import linear_support, multilinear_body
from ..literals import num, zero
from ..passes.applications import explicit_operator
from ..tensors import component_tensor, identity, index_sum, repetition_axes
from .simplification import optimise, simplify


def basis_columns(
    arg: nodes.AbstractExpression, axes: tuple[nodes.Index, ...]
) -> nodes.AbstractExpression:
    """Select one canonical basis per trailing axis without a flattened identity."""
    if axes == ():
        return num(1)

    inner = derived_indices("column", (arg,), len(axes))
    factors = []
    for n, i, j in zip(arg.value_shape[-len(axes) :], axes, inner, strict=True):
        if not isinstance(n, int):
            raise ValueError("Basis columns require fixed extents")
        factors.append(identity(n)[i, j])

    return component_tensor(reduce(mul, factors), *inner)


def extract_blocks(
    a: nodes.Operator | nodes.Application,
) -> dict[tuple[nodes.Variable, ...], nodes.AbstractExpression]:
    """Expand a real multilinear array form into tensors in slot order.

    Each key selects one leaf from each argument of a.opened. The selected
    array axes precede the value axes. Missing blocks are shaped zeros.

    **Simple** — Recover the matrix of a bilinear pairing.

    >>> from uflx.forms import operator, variable
    >>> from uflx.spaces import euclidean_space
    >>> from uflx.optimisation import extract_blocks
    >>> v, u = (variable(euclidean_space(3), name) for name in "vu")
    >>> a = operator(v @ u, v, u)
    >>> extract_blocks(a)[a.bound()].value_shape
    (3, 3)

    **Advanced** — The last mixed slot varies fastest, even for zero blocks.

    >>> from uflx.forms import operator, variable
    >>> from uflx.spaces import euclidean_space
    >>> from uflx.optimisation import extract_blocks
    >>> v, u = (variable(euclidean_space(2), name) for name in "vu")
    >>> q, p = (variable(euclidean_space(3), name) for name in "qp")
    >>> a = operator(v @ u + q @ p, (v, q), (u, p))
    >>> [block.value_shape for block in extract_blocks(a).values()]
    [(2, 2), (2, 3), (3, 2), (3, 3)]
    """
    a = explicit_operator(a)
    body = multilinear_body(a)
    if a.free_indices != () or body.argument_spaces != () or a.scalar_type != "real":
        raise ValueError("Expected a real array form without inherited slots or free indices")

    # Selection commutes with finite sums. Keep each reduction outside
    # its tensor so that independent grids remain separate contributions.
    slots = a.opened.slots
    reductions = _reductions(body) if len(slots) > 0 else []
    if len(reductions) == 0:
        blocks = _array_blocks(body, slots)
        return {key: optimise(value) for key, value in blocks.items()}

    result: dict[tuple[nodes.Variable, ...], nodes.AbstractExpression] = {}
    for term in reductions:
        summand, axes = term.opened
        for key, entry in _array_blocks(summand, slots).items():
            if isinstance(entry, nodes.Zero):
                _ = result.setdefault(key, zero(entry.value_shape, (), (), "real"))
                continue

            first, *rest = repetition_axes(entry, axes, term.extents)
            value = index_sum(entry, first, *rest)
            previous = result.get(key)
            result[key] = (
                value if previous is None or isinstance(previous, nodes.Zero) else previous + value
            )

    return result


def _reductions(body: nodes.AbstractExpression) -> list[nodes.IndexSum]:
    """Collect additive reductions in order, falling back for a general expression."""
    pending = [body]
    terms = []
    while len(pending) > 0:
        match pending.pop():
            case nodes.Sum(left, right):
                pending.extend((right, left))
            case nodes.IndexSum() as term:
                terms.append(term)
            case _:
                return []

    return terms


def _array_blocks(
    body: nodes.AbstractExpression, slots: tuple[tuple[nodes.Variable, ...], ...]
) -> dict[tuple[nodes.Variable, ...], nodes.AbstractExpression]:
    """Select array columns of an open multilinear expression, preserving outer indices."""
    fields = tuple(f for slot in slots for f in slot)
    if any(
        not isinstance(f.space, nodes.EuclideanSpace) or f.scalar_type != "real" for f in fields
    ):
        raise ValueError("Expected real array arguments")

    axes = {f: derived_indices("output", (f,), len(f.value_shape)) for f in fields}
    columns = {f: basis_columns(f, axes[f]) for f in fields}
    zeros = {f: zero_like(f, ()) for f in fields}
    components = derived_indices("result", (body,), len(body.value_shape))

    blocks: dict[tuple[nodes.Variable, ...], nodes.AbstractExpression] = {}
    for key in product(*slots):
        values = {f: columns[f] if f in key else zeros[f] for f in fields}
        selected = optimise(value_substitution(values)(body))
        indices = tuple(i for f in key for i in axes[f]) + components
        shape = tuple(n for f in key for n in f.value_shape) + body.value_shape
        if isinstance(selected, nodes.Zero):
            blocks[key] = zero(shape, body.free_indices, (), "real")
            continue

        entry = selected[components]
        blocks[key] = component_tensor(entry, *repetition_axes(entry, indices, shape))

    return blocks


def group_reductions(expression: nodes.AbstractExpression) -> tuple[nodes.IndexSum, ...]:
    """Fuse a linear combination of finite sums with equal bounds.

    Each result contributes additively to the original expression. Groups
    follow the order of first use. Repeated axes align by position even
    when different terms use different subsets of the indices.

    **Simple** — Add the summands under one shared index.

    >>> from uflx.forms import variable
    >>> from uflx.spaces import euclidean_space
    >>> from uflx.optimisation import group_reductions
    >>> from uflx.tensors import index, index_sum
    >>> x, y = (variable(euclidean_space(3), name) for name in "xy")
    >>> i, j = index("i"), index("j")
    >>> (total,) = group_reductions(index_sum(x[i], i) + index_sum(y[j], j))
    >>> total == index_sum(x[i] + y[i], i)
    True

    **Advanced** — Distinct bounds give separate contributions.

    >>> from uflx.forms import variable
    >>> from uflx.spaces import euclidean_space
    >>> from uflx.optimisation import group_reductions
    >>> from uflx.tensors import index, index_sum
    >>> x, y = variable(euclidean_space(2), "x"), variable(euclidean_space(3), "y")
    >>> i = index("i")
    >>> terms = group_reductions(index_sum(x[i], i) - index_sum(y[i], i))
    >>> [term.extents for term in terms]
    [(2,), (3,)]
    """
    if isinstance(expression, nodes.IndexSum):
        return (expression,)

    groups: dict[tuple[types.Extent, ...], list[nodes.IndexSum]] = {}
    outer: list[nodes.AbstractExpression] = []

    @cache
    def visit(e: nodes.AbstractExpression) -> set[int] | None:
        if isinstance(e, nodes.IndexSum):
            groups.setdefault(e.extents, []).append(e)
            # All the sums are alternatives for the same linear slot.
            return {0}

        support = linear_support(e, visit) if e.is_pointwise else set()
        if bool(support):
            outer.append(e)

        return support

    if not bool(visit(expression)):
        raise ValueError("Expected a linear combination of discrete sums")

    zeros: dict[nodes.AbstractExpression, nodes.AbstractExpression] = {
        term: zero_like(term, term.argument_spaces) for group in groups.values() for term in group
    }
    result = []

    for shape, terms in groups.items():
        # Project onto this group by setting every other sum to zero.
        axes = derived_indices("reduction", tuple(terms), len(shape))
        replacements = zeros.copy()

        for term in terms:
            opened: types.OpenAxes = term.opened
            names = {
                i: j for i, j in zip(opened.axes, axes, strict=True) if isinstance(i, nodes.Index)
            }
            replacements[term] = value_substitution(names)(opened.body)

        # Rebuild in the same opening used to collect the sums. A sum inside
        # a component tensor can refer to the tensor's bound indices.
        for node in outer:
            replacements[node] = map_values(node, lambda child: replacements.get(child, child))

        summand = simplify(replacements[expression])
        if not isinstance(summand, nodes.Zero):
            first, *rest = repetition_axes(summand, axes, shape)
            result.append(index_sum(summand, first, *rest))

    return tuple(result)
