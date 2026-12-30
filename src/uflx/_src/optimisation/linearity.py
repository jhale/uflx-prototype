# SPDX-License-Identifier: MIT
"""Linearity in the slots of a form or the terms of a finite sum."""

from collections.abc import Callable
from functools import cache

from .. import nodes, types
from ..algorithms.completion import zero_like
from ..binding.substitution import value_substitution
from ..indices import derived_indices
from ..nodes.arguments import argument_leaves
from ..nodes.structure import expressions_in
from ..tensors import index_sum, repetition_axes
from .simplification import simplify


def _support(
    e: nodes.AbstractExpression, visit: Callable[[nodes.AbstractExpression], set[int] | None]
) -> set[int] | None:
    """Operands in one linear block share slots. Different blocks must be disjoint."""
    # None denotes an identically zero operand. An empty set denotes a
    # coefficient, which need not vanish when the arguments are zero.
    match e:
        case nodes.Zero() | nodes.Integer(0) | nodes.Float(0.0):
            return None
        case _:
            pass

    operands: dict[object, tuple[nodes.AbstractExpression, ...]] = {
        field: expressions_in(e, (field,)) for field in e.value_fields
    }
    result: set[int] = set()

    for fields in e.linear_in:
        active = [visit(x) for field in fields for x in operands.pop(field)]
        nonzero = [slots for slots in active if slots is not None]
        if not bool(nonzero):
            return None

        first, *rest = nonzero
        if not result.isdisjoint(first) or any(slots != first for slots in rest):
            raise ValueError(f"Cannot establish multilinearity through {type(e).__name__}")

        result.update(first)

    if any(visit(x) for group in operands.values() for x in group):
        raise ValueError(f"Nonlinear argument in {type(e).__name__}")

    return result


def check_multilinear(a: nodes.Form) -> None:
    """Require one linear dependence on each argument slot of a real form.

    Alternative fields of a mixed argument occupy the same slot.
    This structural check is conservative and assumes a lowered form.

    **Simple** — The two factors occupy distinct slots.

    >>> from uflx.forms import form, function, value_space
    >>> from uflx.optimisation import check_multilinear
    >>> u, v = (function(value_space(), name) for name in "uv")
    >>> check_multilinear(form(u * v, u, v))

    **Advanced** — Each term uses one member of a mixed argument.

    >>> from uflx.forms import form, function, value_space
    >>> from uflx.optimisation import check_multilinear
    >>> u, v, p = (function(value_space(), name) for name in "uvp")
    >>> check_multilinear(form(u * v + p * v, (u, p), v))
    """
    body, arguments = a.opened
    slots = {f: i for i, slot in enumerate(arguments) for f in argument_leaves(slot)}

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
        raise ValueError("Unused form argument")


def group_reductions(expression: nodes.AbstractExpression) -> tuple[nodes.IndexSum, ...]:
    """Fuse a linear combination of finite sums with equal bounds.

    Each result contributes additively to the original expression. Groups
    follow the order of first use. Repeated axes align by position even
    when different terms use different subsets of the indices.

    **Simple** — Add the summands under one shared index.

    >>> from uflx.forms import function, value_space
    >>> from uflx.optimisation import group_reductions
    >>> from uflx.tensors import index, index_sum
    >>> x, y = (function(value_space((3,)), name) for name in "xy")
    >>> i, j = index("i"), index("j")
    >>> (total,) = group_reductions(index_sum(x[i], i) + index_sum(y[j], j))
    >>> total == index_sum(x[i] + y[i], i)
    True

    **Advanced** — Distinct bounds give separate contributions.

    >>> from uflx.forms import function, value_space
    >>> from uflx.optimisation import group_reductions
    >>> from uflx.tensors import index, index_sum
    >>> x, y = function(value_space((2,)), "x"), function(value_space((3,)), "y")
    >>> i = index("i")
    >>> terms = group_reductions(index_sum(x[i], i) - index_sum(y[i], i))
    >>> [term.extents for term in terms]
    [(2,), (3,)]
    """
    if isinstance(expression, nodes.IndexSum):
        return (expression,)

    groups: dict[tuple[types.Extent, ...], list[nodes.IndexSum]] = {}

    @cache
    def visit(e: nodes.AbstractExpression) -> set[int] | None:
        if isinstance(e, nodes.IndexSum):
            groups.setdefault(e.extents, []).append(e)
            # All the sums are alternatives for the same linear slot.
            return {0}

        return _support(e, visit) if e.is_pointwise else set()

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
            body, source = term.opened
            names = {i: j for i, j in zip(source, axes, strict=True) if isinstance(i, nodes.Index)}
            replacements[term] = value_substitution(names)(body)

        summand = simplify(value_substitution(replacements)(expression))
        if not isinstance(summand, nodes.Zero):
            first, *rest = repetition_axes(summand, axes, shape)
            result.append(index_sum(summand, first, *rest))

    return tuple(result)
