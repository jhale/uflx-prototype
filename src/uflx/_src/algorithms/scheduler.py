# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Resolve dependencies between hashable keys using an explicit work stack."""

from __future__ import annotations

from collections.abc import Callable, Generator, Hashable, Iterator
from typing import TypeVar, TypeVarTuple, cast

_Args = TypeVarTuple("_Args")
_R = TypeVar("_R")
_K = TypeVar("_K", bound=Hashable)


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

    pending = [(root, visit(root))]
    active.add(root)

    try:
        while len(pending) > 0:
            key, frame = pending[-1]

            try:
                child = next(frame)
            except StopIteration as result:
                done[key] = cast("_R", result.value)  # pyrefly: ignore[explicit-any-use]
                _ = pending.pop()
                active.remove(key)
            else:
                if child not in done:
                    if child in active:
                        raise ValueError("rewrite cycle", child)

                    pending.append((child, visit(child)))
                    active.add(child)
    finally:
        for key, _ in pending:
            active.discard(key)

    return done[root]


class _PendingRequest(BaseException):
    """Interrupt a pure rule on a cache miss, bypassing ordinary exception handlers."""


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
                # resolve already skips completed keys, including the first miss.
                yield from pending_batch(*args)
                pending_batch = None

    def evaluate(*args: *_Args) -> _R:
        return resolve(args, visit, done)

    return evaluate
