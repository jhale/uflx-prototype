# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Walk, analyse and transform the values of a fixed expression graph."""

from __future__ import annotations

from collections.abc import Callable, Container, Hashable, Iterator, Sequence
from typing import TypeVar, TypeVarTuple

from .. import nodes, types
from ..nodes.base import template
from ..nodes.structure import construction_nodes, nodes_in, value_operands

_Args = TypeVarTuple("_Args")
_R = TypeVar("_R")
_K = TypeVar("_K", bound=Hashable)


def walk_graph(roots: Sequence[_K], children: Callable[[_K], Sequence[_K]]) -> Iterator[_K]:
    """Visit each distinct node before its children, in declaration order."""
    pending = list(reversed(roots))
    seen: set[_K] = set()

    while len(pending) > 0:
        node = pending.pop()
        if node not in seen:
            seen.add(node)
            yield node
            pending.extend(reversed(children(node)))


def canonical_operands(root: nodes.Base) -> Iterator[nodes.Base]:
    """Visit operand nodes with bound names represented by their private slots."""
    return walk_graph((root,), lambda n: nodes_in(template(n), n.operand_fields))


def canonical_values(e: nodes.AbstractExpression) -> Iterator[nodes.AbstractExpression]:
    """Inspect private slots only for internal checks invariant under renaming."""
    return walk_graph((e,), lambda x: value_operands(template(x)))


def contains_operation(e: nodes.AbstractExpression, *kinds: type[nodes.AbstractExpression]) -> bool:
    """Check for operations without opening binders or exposing their slots."""
    return any(isinstance(n, kinds) for n in canonical_values(e))


def walk(e: nodes.AbstractExpression) -> Iterator[nodes.AbstractExpression]:
    """Yield each distinct value node once, starting with the root.

    Visit a node before its operands and follow them in declaration order.
    An operator's body is visited even when it contains bound variables. Use
    ``free_variables`` to check whether a variable is free.

    **Simple** — Inspect the order of a sum with a shared operand.

    >>> from uflx.algorithms import walk
    >>> from uflx.arithmetic import num
    >>> a = num(1)
    >>> [type(n).__name__ for n in walk(a + a)]
    ['Sum', 'Integer']

    **Advanced** — List the variables used in an operator, including its bound argument.

    >>> from uflx.algorithms import walk
    >>> from uflx.forms import operator, variable
    >>> from uflx.spaces import euclidean_space
    >>> from uflx.nodes import Variable
    >>> x, y = (variable(name, euclidean_space()) for name in ("x", "y"))
    >>> f = operator(x * x + y, x)
    >>> [n for n in walk(f) if isinstance(n, Variable)] == [f.opened.arguments[0], y]
    True
    """
    return walk_graph((e,), value_operands)


_Operands = tuple[nodes.AbstractExpression, ...]
_Arguments = tuple[types.Construction, ...] | None


def fresh_operands(node: nodes.AbstractExpression) -> tuple[_Operands, _Arguments]:
    """Keep the exact opening used to visit a binder for reconstruction on exit."""
    if node.scope == ():
        return value_operands(node), None

    arguments = node.fresh_arguments()

    children = tuple(
        child
        for field, value in zip(node.construction_fields, arguments, strict=True)
        if field in node.value_fields
        for child in construction_nodes(value)
        if isinstance(child, nodes.AbstractExpression)
    )

    return children, arguments


def postorder(
    root: nodes.AbstractExpression,
    done: Container[nodes.AbstractExpression],
    operands: Callable[[nodes.AbstractExpression], tuple[_Operands, _Arguments]],
) -> Iterator[tuple[nodes.AbstractExpression, _Operands, _Arguments]]:
    """Yield a fixed DAG in operand order. The caller records each result in done."""
    if root in done:
        return

    children, arguments = operands(root)
    pending = [(root, children, arguments, iter(children))]

    while len(pending) > 0:
        node, children, arguments, remaining = pending[-1]
        child = next(remaining, None)

        if child is None:
            _ = pending.pop()
            yield node, children, arguments
        elif child not in done:
            edges, opening = operands(child)
            if len(edges) == 0:
                yield child, edges, opening
            else:
                pending.append((child, edges, opening, iter(edges)))


def analyse(
    root: nodes.AbstractExpression,
    combine: Callable[[nodes.AbstractExpression, tuple[_R, ...]], _R],
) -> dict[nodes.AbstractExpression, _R]:
    """Return a dictionary mapping each value node to its result.

    Call ``combine(node, children)`` once per distinct node. The tuple
    ``children`` holds the results of its operands in order and is empty
    at a leaf. A repeated operand contributes a result at every position.

    **Simple** — Find the depth of an expression, counting a leaf as one level.

    >>> from uflx.algorithms import analyse
    >>> from uflx.arithmetic import num
    >>> a, b = num(1), num(2)
    >>> expr = a * (a + b)
    >>> depth = analyse(expr, lambda node, children: 1 + max(children, default=0))
    >>> depth[a], depth[expr]
    (1, 3)

    **Advanced** — Count leaf occurrences while computing each shared row once.

    >>> from uflx.algorithms import analyse
    >>> from uflx.arithmetic import num
    >>> from uflx.tensors import tensor
    >>> row = tensor((num(1), num(2), num(1)))
    >>> matrix = tensor((row, row))
    >>> def count(node, children):
    ...     return sum(children) if children else 1
    >>> counts = analyse(matrix, count)
    >>> counts[row], counts[matrix], len(counts)
    (3, 6, 4)
    """
    done: dict[nodes.AbstractExpression, _R] = {}
    lookup = done.__getitem__

    for node, children, _ in postorder(root, done, lambda x: (value_operands(x), None)):
        done[node] = combine(node, tuple(map(lookup, children)))

    return done


def tensor_requests(
    node: nodes.AbstractExpression, *context: *_Args
) -> Iterator[tuple[nodes.AbstractExpression, *_Args]]:
    """For rules that map every tensor entry in the same context."""
    if isinstance(node, nodes.Tensor):
        for entry in node.entries:
            yield (entry, *context)
