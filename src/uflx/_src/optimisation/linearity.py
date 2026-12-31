# SPDX-License-Identifier: MIT
"""Linearity in the slots of a form or the terms of a finite sum."""

from collections.abc import Callable
from functools import cache, reduce
from itertools import product
from operator import mul

from .. import nodes, types
from ..algorithms.completion import zero_like
from ..algorithms.reconstruction import map_values
from ..binding.substitution import value_substitution
from ..indices import derived_indices
from ..literals import num, zero
from ..nodes.arguments import argument_leaves
from ..nodes.structure import expressions_in
from ..passes.applications import expand_applications, explicit_operator
from ..tensors import component_tensor, identity, index_sum, repetition_axes
from .simplification import optimise, simplify


def _support(
    e: nodes.AbstractExpression, visit: Callable[[nodes.AbstractExpression], set[int] | None]
) -> set[int] | None:
    """Operands in one linear block share slots. Different blocks must be disjoint."""
    # None denotes an identically zero operand. An empty set denotes a
    # coefficient, which need not vanish when the arguments are zero.
    match e:
        case nodes.Zero() | nodes.Integer(0) | nodes.Float(0.0):
            return None
        case nodes.Application(
            nodes.Variable(space=nodes.DualSpace() | nodes.TensorProductSpace()) as op, args
        ):
            # Each dual factor acts on one argument, jointly on its mixed components.
            groups = ((op,), *map(argument_leaves, args))
            fixed = ()
        case _:
            operands: dict[object, tuple[nodes.AbstractExpression, ...]] = {
                field: expressions_in(e, (field,)) for field in e.value_fields
            }
            groups = tuple(
                tuple(x for field in fields for x in operands.pop(field)) for fields in e.linear_in
            )
            fixed = tuple(operands.values())

    result: set[int] = set()
    for group in groups:
        active = [visit(x) for x in group]
        nonzero = [slots for slots in active if slots is not None]
        if not bool(nonzero):
            return None

        first, *rest = nonzero
        if not result.isdisjoint(first) or any(slots != first for slots in rest):
            raise ValueError(f"Cannot establish multilinearity through {type(e).__name__}")

        result.update(first)

    if any(visit(x) for group in fixed for x in group):
        raise ValueError(f"Nonlinear argument in {type(e).__name__}")

    return result


def check_multilinear(a: nodes.Operator | nodes.Application) -> None:
    """Require one linear dependence on each remaining slot of a real form.

    Alternative fields of a mixed argument occupy the same slot.
    Explicit applications are expanded first. A supplied parameter can
    enter nonlinearly. The check is conservative for other unlowered operations.

    **Simple** — The two factors occupy distinct slots.

    >>> from uflx.forms import operator, variable, value_space
    >>> from uflx.optimisation import check_multilinear
    >>> u, v = (variable(value_space(), name) for name in "uv")
    >>> check_multilinear(operator(u * v, u, v))

    **Advanced** — Each term uses one member of a mixed argument.

    >>> from uflx.forms import operator, variable, value_space
    >>> from uflx.optimisation import check_multilinear
    >>> u, v, p = (variable(value_space(), name) for name in "uvp")
    >>> check_multilinear(operator(u * v + p * v, (u, p), v))
    """
    _ = multilinear_body(explicit_operator(a))


def multilinear_body(a: nodes.Operator) -> nodes.AbstractExpression:
    """Expand applications inside the existing opening before selecting columns."""
    body = expand_applications(a.opened.body)
    arguments = a.opened.slots
    if arguments == ():
        return body

    slots: dict[nodes.AbstractExpression, int] = {
        f: i for i, slot in enumerate(arguments) for f in slot
    }

    @cache
    def visit(e: nodes.AbstractExpression) -> set[int] | None:
        if e in slots:
            return {slots[e]}

        match e:
            case nodes.PullBack(x, _):
                return visit(x)
            case nodes.Determinant(nodes.Tensor(rows)):
                # A directional derivative replaces one row at a time.
                used: set[int] = set()
                for row in rows:
                    active = visit(row)
                    if active is None:
                        return None

                    if not used.isdisjoint(active):
                        raise ValueError("Cannot establish multilinearity through determinant rows")

                    used.update(active)

                return used
            case _:
                return _support(e, visit)

    used = visit(body)
    # An identically zero form is linear in every slot.
    if used is not None and len(used) != len(arguments):
        raise ValueError("Unused operator argument")

    return body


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

    >>> from uflx.forms import operator, variable, value_space
    >>> from uflx.optimisation import extract_blocks
    >>> v, u = (variable(value_space((3,)), name) for name in "vu")
    >>> a = operator(v @ u, v, u)
    >>> extract_blocks(a)[a.bound()].value_shape
    (3, 3)

    **Advanced** — The last mixed slot varies fastest, even for zero blocks.

    >>> from uflx.forms import operator, variable, value_space
    >>> from uflx.optimisation import extract_blocks
    >>> v, u = (variable(value_space((2,)), name) for name in "vu")
    >>> q, p = (variable(value_space((3,)), name) for name in "qp")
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
    if any(not isinstance(f.space, nodes.ValueSpace) or f.scalar_type != "real" for f in fields):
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

    >>> from uflx.forms import variable, value_space
    >>> from uflx.optimisation import group_reductions
    >>> from uflx.tensors import index, index_sum
    >>> x, y = (variable(value_space((3,)), name) for name in "xy")
    >>> i, j = index("i"), index("j")
    >>> (total,) = group_reductions(index_sum(x[i], i) + index_sum(y[j], j))
    >>> total == index_sum(x[i] + y[i], i)
    True

    **Advanced** — Distinct bounds give separate contributions.

    >>> from uflx.forms import variable, value_space
    >>> from uflx.optimisation import group_reductions
    >>> from uflx.tensors import index, index_sum
    >>> x, y = variable(value_space((2,)), "x"), variable(value_space((3,)), "y")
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

        support = _support(e, visit) if e.is_pointwise else set()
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
