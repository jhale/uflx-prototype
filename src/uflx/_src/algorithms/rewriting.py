# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Check expression rewrites and follow their replacements."""

from __future__ import annotations

from collections.abc import Callable, Generator

from .. import nodes, types
from ..literals import complex_literal, num, zero
from ..nodes.static import free_indices
from .reconstruction import rebuild_values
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
    """Descend only where rule returns None. Even the original node prunes its subtree."""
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
    >>> from uflx.forms import function
    >>> from uflx.forms import value_space
    >>> x = function(value_space(), "x")
    >>> scaled = num(2) * x
    >>> bottom_up(x * x, lambda n: scaled if n == x else n) == scaled * scaled
    True
    """
    done: dict[nodes.AbstractExpression, nodes.AbstractExpression] = {}

    for node, _, arguments in postorder(f, done, fresh=True):
        done[node] = rewrite(rebuild_values(node, done, arguments))

    return done[f]


def rewrite(
    f: nodes.AbstractExpression,
    rule: Callable[[nodes.AbstractExpression], nodes.AbstractExpression],
) -> nodes.AbstractExpression:
    """Transform operands first, then check and visit each replacement.

    Return the node unchanged to finish its visit. A replacement must have
    a compatible shape, argument spaces, domain and scalar type. Missing
    free indices are restored. Cycles raise ``ValueError``. The rule must
    also avoid generating an endless sequence of distinct expressions.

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
    >>> from uflx.forms import function
    >>> from uflx.forms import value_space
    >>> from uflx.tensors import index
    >>> v = function(value_space((3,)), "v")
    >>> i = index("i")
    >>> entry = v[i]
    >>> result = rewrite(entry, lambda n: num(7) if n == entry else n)
    >>> result.free_indices == ((i, 3),)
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

        # SH19-SH21. Restoring the original indices can undo the replacement.
        replacement = complete_indices(rebuilt, replacement)

        if replacement == rebuilt:
            return rebuilt

        yield replacement

        return done[replacement]

    return lambda root: resolve(root, visit, done, active)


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
    """Restore a rewrite's lost family indices, rejecting incompatible signatures.

    Promote real replacements into the original complex arithmetic before
    restoring indices. Call before rebuilding a parent that binds an index.
    """
    return complete_rewrite(original, replacement, original.domain, original.free_indices)


def complete_rewrite(
    original: nodes.AbstractExpression,
    replacement: nodes.AbstractExpression,
    domain: types.FieldDomain | None,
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

    return complete_family(indices, promote(original, replacement))


def complete_family(
    indices: tuple[tuple[nodes.Index, int | nodes.AbstractExtent], ...],
    replacement: nodes.AbstractExpression,
) -> nodes.AbstractExpression:
    """Restore missing family axes after substitution, including unused arguments."""
    expected, actual = dict(indices), dict(replacement.free_indices)
    if not actual.items() <= expected.items():
        raise ValueError("a replacement introduces an index or changes its extent")

    if actual.keys() == expected.keys():
        return replacement

    if isinstance(replacement, nodes.Zero):
        return zero(
            replacement.value_shape, indices, replacement.argument_spaces, replacement.scalar_type
        )

    from ..indices import derived_indices
    from ..tensors import broadcast_to, component_tensor, indexed

    # SH06. Selecting a repeated value preserves an index without introducing a sum.
    for i, n in indices:
        if i in actual:
            continue

        axes = derived_indices(
            "uflx.complete_indices", (indices, replacement, i), len(replacement.value_shape)
        )
        repeated = broadcast_to(replacement, (n, *replacement.value_shape))
        selected = indexed(repeated, i, *axes)
        replacement = component_tensor(selected, *axes)

    return replacement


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
