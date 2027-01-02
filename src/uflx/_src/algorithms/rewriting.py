# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Check expression rewrites and follow their replacements."""

from __future__ import annotations

from collections.abc import Callable, Generator

from .. import nodes
from .completion import check_rewrite
from .reconstruction import preserve_domain, rebuild_values
from .scheduler import resolve
from .traversal import fresh_operands, postorder


def visit_operands(
    node: nodes.AbstractExpression,
    done: dict[nodes.AbstractExpression, nodes.AbstractExpression],
) -> Generator[nodes.AbstractExpression, None, nodes.AbstractExpression]:
    """Fresh declarations keep names from earlier inspections free during a rewrite."""
    children, arguments = fresh_operands(node)
    yield from children
    return rebuild_values(node, done, arguments)


def top_down(
    root: nodes.AbstractExpression,
    rule: Callable[[nodes.AbstractExpression], nodes.AbstractExpression | None],
) -> nodes.AbstractExpression:
    """Apply rule to each distinct node reached before visiting its operands.

    Return None to transform the operands and rebuild the node. Return an
    expression to use it as supplied and stop descending at this node.
    Returning the original node preserves its entire subtree.

    **Simple** — Replace a leaf without visiting its replacement.

    >>> from uflx.algorithms import top_down
    >>> from uflx.arithmetic import num
    >>> a, b = num(1), num(2)
    >>> top_down(a + b, lambda n: a * a if n == a else None) == a * a + b
    True

    **Advanced** — Keep a product intact while changing a shared operand elsewhere.

    >>> from uflx.algorithms import top_down
    >>> from uflx.forms import variable
    >>> from uflx.spaces import euclidean_space
    >>> x, y = (variable(name, euclidean_space()) for name in ("x", "y"))
    >>> product = x * x
    >>> replacements = {product: product, x: y}
    >>> top_down(product + x, replacements.get) == product + y
    True
    """
    done: dict[nodes.AbstractExpression, nodes.AbstractExpression] = {}

    def visit(
        node: nodes.AbstractExpression,
    ) -> Generator[nodes.AbstractExpression, None, nodes.AbstractExpression]:
        replacement = rule(node)
        if replacement is not None:
            return replacement

        return (yield from visit_operands(node, done))

    return resolve(root, visit, done)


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
    >>> from uflx.forms import variable
    >>> from uflx.spaces import euclidean_space
    >>> x = variable("x", euclidean_space())
    >>> scaled = num(2) * x
    >>> bottom_up(x * x, lambda n: scaled if n == x else n) == scaled * scaled
    True
    """
    done: dict[nodes.AbstractExpression, nodes.AbstractExpression] = {}

    for node, _, arguments in postorder(f, done, fresh_operands):
        done[node] = rewrite(rebuild_values(node, done, arguments))

    return done[f]


def rewrite(
    f: nodes.AbstractExpression,
    rule: Callable[[nodes.AbstractExpression], nodes.AbstractExpression],
) -> nodes.AbstractExpression:
    """Transform operands first, then check and visit each replacement.

    Return the node unchanged to finish its visit. A replacement must have
    a compatible shape, argument spaces, domain and scalar type. A rewrite
    can drop free indices but cannot introduce them or change their extents.
    Bind before rewriting or save the ranges to bind the result afterwards.
    Spatially constant numerical results retain their field domain.
    An explicit Boolean literal remains a domain-independent truth value.
    Cycles raise ``ValueError``. The rule must also avoid generating an endless
    sequence of distinct expressions.

    **Simple** — Follow a replacement chain to its end.

    >>> from uflx.algorithms import rewrite
    >>> from uflx.arithmetic import num
    >>> a, b, c = map(num, (1, 2, 3))
    >>> steps = {a: b, b: c}
    >>> rewrite(a, lambda n: steps.get(n, n)) == c
    True

    **Advanced** — Replace every component by a constant and keep the index range.

    >>> from uflx.algorithms import rewrite
    >>> from uflx.arithmetic import num
    >>> from uflx.forms import variable
    >>> from uflx.spaces import euclidean_space
    >>> from uflx.tensors import index, index_sum
    >>> v = variable("v", euclidean_space(3))
    >>> i = index("i")
    >>> entry = v[i]
    >>> axes = entry.free_indices
    >>> result = rewrite(entry, lambda n: num(7) if n == entry else n)
    >>> result is num(7)
    True
    >>> index_sum(result, *axes) is index_sum(num(7), 3)
    True
    """
    return value_rewriter(rule)(f)


def value_rewriter(
    rule: Callable[[nodes.AbstractExpression], nodes.AbstractExpression],
    *,
    operands: Callable[
        [nodes.AbstractExpression, dict[nodes.AbstractExpression, nodes.AbstractExpression]],
        Generator[nodes.AbstractExpression, None, nodes.AbstractExpression],
    ] = visit_operands,
    normal: str | None = None,
) -> Callable[[nodes.AbstractExpression], nodes.AbstractExpression]:
    """Share results and cycle detection when a rule requests nested rewrites."""
    done: dict[nodes.AbstractExpression, nodes.AbstractExpression] = {}
    active: set[nodes.AbstractExpression] = set()

    def visit(
        node: nodes.AbstractExpression,
    ) -> Generator[nodes.AbstractExpression, None, nodes.AbstractExpression]:
        # Pure algebra passes can remember a fixed point on the immutable
        # result. Never retain a replacement or memoise a public callback.
        if normal is not None and normal in node.__dict__:
            return node

        rebuilt = yield from operands(node, done)
        replacement = rule(rebuilt)

        if replacement == rebuilt:
            if normal is not None:
                rebuilt.__dict__[normal] = True

            return rebuilt

        replacement = check_rewrite(rebuilt, replacement)

        if replacement == rebuilt:
            return rebuilt

        yield replacement

        return done[replacement]

    def transform(root: nodes.AbstractExpression) -> nodes.AbstractExpression:
        return preserve_domain(root, resolve(root, visit, done, active))

    return transform
