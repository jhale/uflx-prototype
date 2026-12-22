# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Exact comparison of expression graphs modulo renaming of bound names."""

from __future__ import annotations

from collections.abc import Generator
from typing import NamedTuple, TypeAlias

from .. import nodes
from ..algorithms.scheduler import resolve
from ..nodes.base import construction_equal, construction_field
from ..nodes.structure import construction_nodes
from ..types import Construction
from .occurrence import bound_in
from .scope import binding_signature

_Bindings: TypeAlias = tuple[tuple[nodes.Function | nodes.Index, tuple[int, int]], ...]


class _Comparison(NamedTuple):
    left: Construction
    right: Construction
    left_bindings: _Bindings
    right_bindings: _Bindings


def _enter(bindings: _Bindings, binder: nodes.Base) -> _Bindings:
    names = binder.bound()
    if names == ():
        return bindings

    inherited = tuple(
        (name, (depth + 1, slot)) for name, (depth, slot) in bindings if not bound_in(name, binder)
    )
    return inherited + tuple((name, (0, slot)) for slot, name in enumerate(names))


def _address(name: nodes.Function | nodes.Index, bindings: _Bindings) -> tuple[int, int] | None:
    return next((address for bound, address in bindings if bound == name), None)


def alpha_equivalent(left: nodes.Base, right: nodes.Base) -> bool:
    """Check whether two expressions differ only in the names they bind.

    Bound arguments and summed indices may be renamed consistently.
    Free names, labels and the order of operations still matter.

    **Simple** — Rename a form argument.

    >>> from uflx.binding import alpha_equivalent
    >>> from uflx.forms import form, function
    >>> from uflx.geometry import euclidean_space
    >>> u, v = (function(euclidean_space(), name) for name in ("u", "v"))
    >>> alpha_equivalent(form(u, (u,)), form(v, (v,)))
    True
    >>> alpha_equivalent(u, v)
    False

    **Advanced** — Compare sums written with different dummy indices.

    >>> from uflx.binding import alpha_equivalent
    >>> from uflx.forms import function
    >>> from uflx.geometry import euclidean_space
    >>> from uflx.tensors import index, index_sum
    >>> v = function(euclidean_space((3,)), "v")
    >>> i, j = index("i"), index("j")
    >>> alpha_equivalent(index_sum(v[i] * v[i], (i,)), index_sum(v[j] * v[j], (j,)))
    True
    """
    # Cache keys retain only bindings relevant to each subtree, with their
    # lexical addresses. This lets unrelated enclosing scopes share work.

    if left is right:
        return True

    dependency_cache: dict[nodes.Base, frozenset[nodes.Function | nodes.Index]] = {}
    signatures: dict[nodes.Base, tuple[Construction, ...]] = {}

    def dependencies(
        value: Construction,
    ) -> Generator[nodes.Base, None, set[nodes.Function | nodes.Index]]:
        result: set[nodes.Function | nodes.Index] = set()
        for child in construction_nodes(value):
            yield child
            result.update(dependency_cache[child])
        return result

    def node_dependencies(
        node: nodes.Base,
    ) -> Generator[nodes.Base, None, frozenset[nodes.Function | nodes.Index]]:
        signature = binding_signature(node)
        signatures[node] = signature

        result = yield from dependencies(signature)
        if isinstance(node, nodes.Function | nodes.Index):
            result.add(node)

        names = node.bound()
        for field in node.construction_fields:
            if field in node.labels:
                continue

            field_names = yield from dependencies(construction_field(node, field))
            if field in node.scope:
                field_names.difference_update(names)
            result.update(field_names)

        return frozenset(result)

    def project(node: nodes.Base, bindings: _Bindings) -> _Bindings:
        relevant = resolve(node, node_dependencies, dependency_cache)
        return tuple(pair for pair in bindings if pair[0] in relevant)

    pending = [_Comparison(left, right, (), ())]
    seen: set[tuple[nodes.Base, nodes.Base, _Bindings, _Bindings]] = set()

    def compare_nodes(
        a: nodes.Base, b: nodes.Base, left_bindings: _Bindings, right_bindings: _Bindings
    ) -> bool:
        if a is b and left_bindings == right_bindings:
            return True

        left_bindings = project(a, left_bindings)
        right_bindings = project(b, right_bindings)
        if a is b and left_bindings == right_bindings:
            return True

        key = (a, b, left_bindings, right_bindings)
        if key in seen:
            return True
        seen.add(key)

        if isinstance(a, nodes.Function | nodes.Index) and isinstance(
            b, nodes.Function | nodes.Index
        ):
            left_address = _address(a, left_bindings)
            right_address = _address(b, right_bindings)
            if left_address is not None or right_address is not None:
                return left_address == right_address
            # Free functions retain their labels, but their spaces may depend
            # on a name bound outside this node. Compare those fields below.

        outer_bindings = (left_bindings, right_bindings)
        inner_bindings = (_enter(left_bindings, a), _enter(right_bindings, b))

        for field in reversed(a.construction_fields):
            x, y = construction_field(a, field), construction_field(b, field)
            if field in a.labels:
                if not construction_equal(x, y):
                    return False
                continue

            field_bindings = inner_bindings if field in a.scope else outer_bindings
            pending.append(_Comparison(x, y, *field_bindings))

        pending.append(_Comparison(signatures[a], signatures[b], *outer_bindings))
        return True

    while len(pending) > 0:
        a, b, left_bindings, right_bindings = pending.pop()
        if type(a) is not type(b):
            return False

        if isinstance(a, tuple) and isinstance(b, tuple):
            if len(a) != len(b):
                return False
            pending.extend(
                _Comparison(x, y, left_bindings, right_bindings)
                for x, y in zip(reversed(a), reversed(b), strict=True)
            )
        elif isinstance(a, nodes.Base) and isinstance(b, nodes.Base):
            if not compare_nodes(a, b, left_bindings, right_bindings):
                return False
        elif not construction_equal(a, b):
            return False

    return True
