# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Canonicalise binders inside ordinary UFLx graphs.

An address is the height of a binder above its innermost scope and a slot.
Wrapping a closed operator leaves all its addresses unchanged. The same
address labels a declaration and its uses, even under another binder. Thus
ordinary index validation can still associate a use with its declared axis.
"""

from __future__ import annotations

from collections.abc import Generator
from typing import TypeAlias, TypeVar, cast, final

from .. import nodes
from ..algorithms.reconstruction import map_construction, rebuild_fields
from ..algorithms.scheduler import resolve
from ..forms import variable
from ..indices import index
from ..nodes.base import Base, construction_field, template
from ..nodes.structure import construction_nodes
from . import analysis
from .analysis import Name
from .occurrence import occurs

_Bindings: TypeAlias = tuple[tuple[Name, Name], ...]
_Request: TypeAlias = tuple[Base, _Bindings]
_T = TypeVar("_T", bound=Base)


@final
class Bound(Base):
    """An internal name, distinct from every ordinary string or tuple label."""

    identifier = "uflx.Bound"
    level: int
    slot: int


def is_bound(name: Name) -> bool:
    return (
        isinstance(name.label, tuple) and len(name.label) == 1 and isinstance(name.label[0], Bound)
    )


def bind_indices(root: _T) -> _T:
    """Assign the outer slots without revisiting any inner declarations."""
    from .substitution import fill_slots

    facts = analysis.analyse(root)
    level = facts.height - 1
    for axis in facts.indices:
        if is_bound(axis) and cast("Bound", axis.label[0]).level <= level:
            raise ValueError("outer index needs a fresh name")

    mapping = {}
    for i, name in enumerate(template(root).bound()):
        target = index((Bound(level, i),))
        if target is not name:
            mapping[name] = target

    return cast("_T", fill_slots(root, mapping))


def _inner_bindings(
    node: Base, outer: _Bindings, done: dict[_Request, Base]
) -> Generator[_Request, None, _Bindings]:
    """Assign canonical slots in declaration order, with local names taking precedence."""
    level = analysis.height(node) - 1
    local: list[tuple[Name, Name]] = []

    for i, name in enumerate(template(node).bound()):
        label = (Bound(level, i),)
        if isinstance(name, nodes.Index):
            local.append((name, index(label)))
            continue

        # A variable's space can depend on an outer coordinate field.
        yield name.space, outer
        space = done[name.space, outer]
        assert isinstance(space, nodes.AbstractSpace)
        local.append((name, variable(label, space)))

    # Slot numbers can coincide while repairing binder heights after substitution.
    return tuple(local) + outer


def _close_fields(
    node: Base, outer: _Bindings, inner: _Bindings, done: dict[_Request, Base]
) -> Generator[_Request, None, Base]:
    """Close the body and declarations together, leaving external operands in outer scope."""
    raw = template(node)
    changes = {}

    for field in node.lexical_fields:
        bindings = inner if field in node.scope else outer
        value = construction_field(raw, field)

        for child in construction_nodes(value):
            yield child, bindings

        mapped = map_construction(value, lambda child: done[child, bindings])
        if mapped is not value:
            changes[field] = mapped

    if len(changes) == 0:
        return node

    result = rebuild_fields(raw, changes)
    assert isinstance(result, Base)
    return result


def close(root: _T) -> _T:
    """Assign canonical slots to a new binder or repair heights after slot filling."""
    if (
        isinstance(root, nodes.IndexSum | nodes.ComponentTensor)
        and template(root) is root
        and root.bound() != ()
    ):
        return bind_indices(root)

    done: dict[_Request, Base] = {}
    free: set[Name] = set()

    def visit(request: _Request) -> Generator[_Request, None, Base]:
        node, outer = request
        if isinstance(node, Name):
            for name, target in outer:
                if name is node:
                    return target

            if is_bound(node):
                raise ValueError("bound slot outside its scope")

        inner = outer
        if node.scope != ():
            # Ignore unrelated outer names so shared bodies reuse the same request.
            known = analysis.cached_free_names(node)
            if known is None:
                outer = tuple((name, target) for name, target in outer if occurs(name, node))
            else:
                outer = tuple((name, target) for name, target in outer if name in known)
                if outer == ():
                    free.update(known)
                    return node

            inner = yield from _inner_bindings(node, outer, done)

        result = yield from _close_fields(node, outer, inner, done)
        if isinstance(result, Name):
            free.add(result)

        return result

    result = resolve((root, ()), visit, done)
    if result.scope != ():
        analysis.cache_free_names(result, frozenset(free))

    return cast("_T", result)
