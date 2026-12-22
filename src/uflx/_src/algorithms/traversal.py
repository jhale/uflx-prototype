# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Walk, analyse and transform the values of a fixed expression graph."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterator, Sequence
from typing import TypeVar, TypeVarTuple

from .. import nodes
from ..nodes.structure import value_operands
from .reconstruction import rebuild_values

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


def walk(e: nodes.AbstractExpression) -> Iterator[nodes.AbstractExpression]:
    """Yield each distinct value node once, starting with the root.

    Visit a node before its operands and follow them in declaration order.
    A form's body is visited even when it contains bound variables. Use
    ``occurs_in_values`` to check whether a variable is free.

    **Simple** — Inspect the order of a sum with a shared operand.

    >>> from uflx.algorithms import walk
    >>> from uflx.arithmetic import num
    >>> a = num(1)
    >>> [type(n).__name__ for n in walk(a + a)]
    ['Sum', 'Integer']

    **Advanced** — List the functions used in a form, including its bound argument.

    >>> from uflx.algorithms import walk
    >>> from uflx.forms import form, function
    >>> from uflx.geometry import euclidean_space
    >>> from uflx.nodes import Function
    >>> x, y = (function(euclidean_space(), name) for name in ("x", "y"))
    >>> f = form(x * x + y, (x,))
    >>> [n for n in walk(f) if isinstance(n, Function)] == [f.arguments[0], y]
    True
    """
    return walk_graph((e,), value_operands)


def everywhere(
    e: nodes.AbstractExpression, holds: Callable[[nodes.AbstractExpression], bool]
) -> bool:
    return all(map(holds, walk(e)))


def postorder(root: nodes.AbstractExpression) -> Iterator[nodes.AbstractExpression]:
    """Yield each value node once, after its operands in declaration order."""
    seen = {root}
    pending = [(root, iter(value_operands(root)))]
    while len(pending) > 0:
        node, children = pending[-1]
        child = next(children, None)
        if child is None:
            _ = pending.pop()
            yield node
        elif child not in seen:
            seen.add(child)
            pending.append((child, iter(value_operands(child))))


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
    for node in postorder(root):
        children = tuple(done[child] for child in value_operands(node))
        done[node] = combine(node, children)
    return done


def bottom_up(
    f: nodes.AbstractExpression,
    rewrite: Callable[[nodes.AbstractExpression], nodes.AbstractExpression],
) -> nodes.AbstractExpression:
    """Transform each distinct input node once, after its operands.

    The rule receives the node rebuilt with its transformed operands.
    Its replacement is used as supplied. Use ``rewrite`` to check and
    process replacements too.

    **Simple** — Follow just the first step of a replacement chain.

    >>> from uflx.algorithms import bottom_up
    >>> from uflx.arithmetic import num
    >>> a, b, c = map(num, (1, 2, 3))
    >>> steps = {a: b, b: c}
    >>> bottom_up(a, lambda n: steps.get(n, n)) == b
    True

    **Advanced** — Scale each input once, even though the new expression contains it.

    >>> from uflx.algorithms import bottom_up
    >>> from uflx.arithmetic import num
    >>> from uflx.forms import function
    >>> from uflx.geometry import euclidean_space
    >>> x = function(euclidean_space(), "x")
    >>> scaled = num(2) * x
    >>> bottom_up(x * x, lambda n: scaled if n == x else n) == scaled * scaled
    True
    """
    done: dict[nodes.AbstractExpression, nodes.AbstractExpression] = {}
    for node in postorder(f):
        done[node] = rewrite(rebuild_values(node, done))
    return done[f]


def tensor_requests(
    node: nodes.AbstractExpression, *context: *_Args
) -> Iterator[tuple[nodes.AbstractExpression, *_Args]]:
    """For rules that map every tensor entry in the same context."""
    if isinstance(node, nodes.Tensor):
        for entry in node.entries:
            yield (entry, *context)
