# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Graph reconstruction and traversal of dependencies or expression values."""

from __future__ import annotations

from collections.abc import Callable, Generator, Hashable, Iterator, Mapping, Sequence
from dataclasses import Field
from typing import Concatenate, ParamSpec, TypeVar, TypeVarTuple, cast

from .. import nodes, types
from ..nodes.base import construction_equal, construction_field
from ..nodes.structure import value_operands
from ..types import Construction

_Expression = TypeVar("_Expression", bound=nodes.AbstractExpression)
_P = ParamSpec("_P")
_Args = TypeVarTuple("_Args")
_R = TypeVar("_R")
_K = TypeVar("_K", bound=Hashable)


def rebuild(e: nodes.Base, **changes: Construction) -> Construction:
    """Rebuild using public constructor keywords."""
    if not changes.keys() <= set(e.argument_names):
        raise TypeError(f"{type(e).__name__} takes the arguments {e.argument_names}")
    return rebuild_fields(e, {e.field_named(name): value for name, value in changes.items()})


def rebuild_fields(
    e: nodes.Base, changes: Mapping[Field[Construction], Construction]
) -> Construction:
    """Replace construction arguments by field identity, preserving their positional order."""
    if not changes.keys() <= set(e.construction_fields):
        raise ValueError(f"unknown construction field for {type(e).__name__}")
    values = tuple(
        changes.get(f, v)
        for f, v in zip(e.construction_fields, e.construction_arguments, strict=True)
    )
    if construction_equal(values, e.construction_arguments):
        return e

    from ..spaces import conjugate_space, dual_space

    if isinstance(e, nodes.ConjugateSpace):
        return conjugate_space(cast("nodes.AbstractFunctionSpace", values[0]))
    if isinstance(e, nodes.DualSpace):
        return dual_space(cast("types.Argument[nodes.AbstractFunctionSpace]", values[0]))
    return type(e)(*values)


def map_construction(value: Construction, fn: Callable[[nodes.Base], Construction]) -> Construction:
    if not isinstance(value, tuple):
        return fn(value) if isinstance(value, nodes.Base) else value

    # Each parent saves its position and its copy, allocated only on the first change.
    parents: list[tuple[tuple[Construction, ...], int, list[Construction] | None]] = []
    entries = value
    i = 0
    items: list[Construction] | None = None

    while True:
        if i == len(entries):
            mapped: Construction = entries if items is None else tuple(items)
            if len(parents) == 0:
                return mapped
            entries, i, items = parents.pop()
        else:
            item = entries[i]
            if isinstance(item, tuple):
                parents.append((entries, i, items))
                entries, i, items = item, 0, None
                continue
            mapped = fn(item) if isinstance(item, nodes.Base) else item

        if mapped is not entries[i]:
            if items is None:
                items = list(entries)
            items[i] = mapped
        i += 1


def map_fields(
    e: nodes.Base,
    fn: Callable[[nodes.Base], Construction],
    names: Sequence[Field[Construction] | str] | None = None,
) -> Construction:
    """Apply fn to nodes in the selected construction fields, or all by default."""
    changes: dict[Field[Construction], Construction] = {}
    for key in e.construction_fields if names is None else names:
        field = e.field_named(key) if isinstance(key, str) else key
        if field not in e.construction_fields:
            raise ValueError(f"unknown construction field for {type(e).__name__}")
        value = construction_field(e, field)
        mapped = map_construction(value, fn)
        if mapped is not value:
            changes[field] = mapped
    return rebuild_fields(e, changes) if len(changes) != 0 else e


def map_values(
    e: _Expression,
    fn: Callable[[nodes.AbstractExpression], nodes.AbstractExpression],
    names: Sequence[Field[Construction] | str] | None = None,
) -> _Expression:
    """Map fn over the immediate value operands, including those in tuple-valued fields."""
    selected = e.value_fields if names is None else names
    mapped = map_fields(e, lambda child: fn(cast("nodes.AbstractExpression", child)), selected)
    return cast("_Expression", mapped)


def map_value_fields(
    e: _Expression,
    transforms: Mapping[
        Field[Construction], Callable[[nodes.AbstractExpression], nodes.AbstractExpression]
    ],
) -> _Expression:
    """Transform occurrences by field, rebuilding once even when operands coincide."""

    def mapped(
        field: Field[Construction],
        transform: Callable[[nodes.AbstractExpression], nodes.AbstractExpression],
    ) -> Construction:
        return map_construction(
            construction_field(e, field),
            lambda v: transform(v) if isinstance(v, nodes.AbstractExpression) else v,
        )

    return cast(
        "_Expression", rebuild_fields(e, {f: mapped(f, fn) for f, fn in transforms.items()})
    )


def memoized(rule: Callable[Concatenate[Callable[_P, _R], _P], _R]) -> Callable[_P, _R]:
    """Give rule a recursive visitor with a cache shared for the lifetime of the visitor."""
    memo: dict[tuple[object, ...], _R] = {}

    def recurse(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        key = (*args, *kwargs.items())
        if key not in memo:
            memo[key] = rule(recurse, *args, **kwargs)
        return memo[key]

    return recurse


def resolve(
    root: _K,
    visit: Callable[[_K], Generator[_K, None, _R]],
    done: dict[_K, _R],
    active: set[_K] | None = None,
) -> _R:
    """Run a depth-first visit on an explicit stack.

    A visit yields dependency keys and returns its result. When it resumes,
    the requested result is in done. Requesting an active ancestor is a cycle.
    """
    if root in done:
        return done[root]

    if active is None:
        active = set()
    if root in active:
        raise ValueError("rewrite cycle", root)

    def requests(key: _K) -> Iterator[_K]:
        done[key] = yield from visit(key)

    pending = [(root, requests(root))]
    active.add(root)

    try:
        while len(pending) > 0:
            key, frame = pending[-1]
            try:
                child = next(frame)
            except StopIteration:
                _ = pending.pop()
                active.remove(key)
            else:
                if child not in done:
                    if child in active:
                        raise ValueError("rewrite cycle", child)
                    active.add(child)
                    pending.append((child, requests(child)))
    finally:
        active.difference_update(key for key, _ in pending)

    return done[root]


class _PendingRequest(BaseException):
    """Suspend a pure rule until its requested result is available."""


def tensor_requests(
    node: nodes.AbstractExpression, *context: *_Args
) -> Iterator[tuple[nodes.AbstractExpression, *_Args]]:
    """For rules that map every tensor entry in the same context."""
    if isinstance(node, nodes.Tensor):
        for entry in node.entries:
            yield (entry, *context)


def resolve_requests(
    rule: Callable[[Callable[[*_Args], _R], *_Args], _R],
    *,
    batch: Callable[[*_Args], Iterator[tuple[*_Args]]] | None = None,
) -> Callable[[*_Args], _R]:
    """Evaluate a pure rule on demand using the same work stack as graph rewrites.

    A rule can request children conditionally through its synchronous callback.
    On a cache miss, resolve that child and replay the rule with the result available.
    On the first miss only, batch may also yield dependencies guaranteed to
    be requested by this rule. This avoids replaying a growing prefix for
    every operand of a wide node. A rule returning without a miss skips it.
    Ordinary exceptions from the rule propagate to the caller.
    """
    done: dict[tuple[*_Args], _R] = {}

    def request(*args: *_Args) -> _R:
        if args not in done:
            raise _PendingRequest(args)
        return done[args]

    def visit(args: tuple[*_Args]) -> Generator[tuple[*_Args], None, _R]:
        pending_batch = batch
        while True:
            try:
                return rule(request, *args)
            except _PendingRequest as missing:
                child = cast("tuple[*_Args]", missing.args[0])
            yield child
            if pending_batch is not None:
                for key in pending_batch(*args):
                    if key not in done:
                        yield key
                pending_batch = None

    def evaluate(*args: *_Args) -> _R:
        return resolve(args, visit, done)

    return evaluate


def analyse(
    root: nodes.AbstractExpression,
    combine: Callable[[nodes.AbstractExpression, tuple[_R, ...]], _R],
) -> dict[nodes.AbstractExpression, _R]:
    """Return one analysis result per distinct value node, including the root.

    Call combine once per distinct node, with an empty tuple at leaves.
    Repeated operands occupy repeated positions in declaration order.
    All value operands are visited. The returned dictionary belongs to the caller.
    """
    done: dict[nodes.AbstractExpression, _R] = {}

    def visit(node: nodes.AbstractExpression) -> Generator[nodes.AbstractExpression, None, _R]:
        operands = value_operands(node)
        yield from operands
        return combine(node, tuple(map(done.__getitem__, operands)))

    _ = resolve(root, visit, done)
    return done


def value_rewriter(
    rule: Callable[[nodes.AbstractExpression], nodes.AbstractExpression],
    complete: Callable[
        [nodes.AbstractExpression, nodes.AbstractExpression], nodes.AbstractExpression
    ]
    | None = None,
) -> Callable[[nodes.AbstractExpression], nodes.AbstractExpression]:
    """Share completed values and cycle detection across all requests in one traversal."""
    done: dict[nodes.AbstractExpression, nodes.AbstractExpression] = {}
    active: set[nodes.AbstractExpression] = set()

    def visit(
        e: nodes.AbstractExpression,
    ) -> Generator[nodes.AbstractExpression, None, nodes.AbstractExpression]:
        changed = False
        for child in value_operands(e):
            yield child
            if done[child] is not child:
                changed = True

        rebuilt = map_values(e, done.__getitem__) if changed else e
        replacement = rule(rebuilt)
        if complete is None:
            return replacement

        if replacement != rebuilt:
            replacement = complete(rebuilt, replacement)
            if replacement != rebuilt:
                yield replacement
                return done[replacement]
        return rebuilt

    return lambda root: resolve(root, visit, done, active)


def bottom_up(
    f: nodes.AbstractExpression,
    rewrite: Callable[[nodes.AbstractExpression], nodes.AbstractExpression],
) -> nodes.AbstractExpression:
    """Apply the rule once per distinct input node, after visiting its operands.

    Accept replacements as supplied. Use rewrite to check and visit them.
    """
    return value_rewriter(rewrite)(f)


def walk(roots: Sequence[_K], children: Callable[[_K], Sequence[_K]]) -> Iterator[_K]:
    """Visit each distinct node before its children, in declaration order."""
    pending = list(reversed(roots))
    seen: set[_K] = set()

    while len(pending) > 0:
        node = pending.pop()
        if node not in seen:
            seen.add(node)
            yield node
            pending.extend(reversed(children(node)))


def preorder(e: nodes.AbstractExpression) -> Iterator[nodes.AbstractExpression]:
    """Visit each distinct value node before its operands, in declaration order."""
    return walk((e,), value_operands)


def everywhere(
    e: nodes.AbstractExpression, holds: Callable[[nodes.AbstractExpression], bool]
) -> bool:
    return all(map(holds, preorder(e)))
