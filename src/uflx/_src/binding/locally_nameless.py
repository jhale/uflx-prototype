# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Canonicalise binders inside ordinary UFLx graphs.

An address is the height of a binder above its innermost scope and a slot.
Wrapping a closed form leaves all its addresses unchanged. The same
address labels a declaration and its uses, even under another binder. Thus
ordinary index validation can still associate a use with its declared axis.
"""

from __future__ import annotations

from collections.abc import Generator
from dataclasses import Field
from typing import TypeAlias, TypeVar, cast, final

from .. import nodes
from ..algorithms.reconstruction import map_construction, rebuild_fields
from ..algorithms.scheduler import resolve
from ..forms import function
from ..indices import index
from ..nodes.base import Base, construction_field, template
from ..nodes.structure import construction_nodes, dependencies_without_labels
from ..types import Construction
from .occurrence import bound_in, occurs

Name: TypeAlias = nodes.Function | nodes.Index
_Bindings: TypeAlias = tuple[tuple[Name, Name], ...]
_Request: TypeAlias = tuple[Base, _Bindings]
_T = TypeVar("_T", bound=Base)


@final
class Bound(Base):
    """An internal name, distinct from every ordinary string or tuple label."""

    identifier = "uflx.Bound"
    level: int
    slot: int


def nonlabels(node: Base) -> tuple[Field[Construction], ...]:
    """Lexical binding leaves labels opaque."""
    if node.labels == ():
        return node.construction_fields

    return tuple(f for f in node.construction_fields if f not in node.labels)


def is_bound(name: Name) -> bool:
    return (
        isinstance(name.label, tuple) and len(name.label) == 1 and isinstance(name.label[0], Bound)
    )


def height(root: Base | int) -> int:
    """Count nested binders on the longest path, ignoring opaque labels."""
    if isinstance(root, int):
        return 0

    done: dict[Base, int] = {}

    def visit(node: Base) -> Generator[Base, None, int]:
        cached = vars(node).get("uflx.height")
        if cached is not None:
            return cast("int", cached)

        children = dependencies_without_labels(template(node))
        yield from children
        height = max((done[child] for child in children), default=0) + bool(template(node).bound())

        # Include spaces, domains and symbolic extents, unlike mathematical free_indices.
        if not isinstance(node, nodes.Index):
            indices: set[nodes.Index] = set()
            for child in children:
                if isinstance(child, nodes.Index):
                    indices.add(child)
                else:
                    indices.update(cast("frozenset[nodes.Index]", vars(child)["uflx.indices"]))

            if isinstance(node, nodes.IndexSum | nodes.ComponentTensor):
                indices.difference_update(template(node).opened.indices)

            vars(node)["uflx.indices"] = frozenset(indices)

        vars(node)["uflx.height"] = height
        return height

    return resolve(root, visit, done)


class SlotConflict(ValueError):
    """A new binder would overlap a surrounding slot."""


def bind_indices(root: _T) -> _T:
    """Assign the outer slots without revisiting any inner declarations."""
    from .substitution import fill_slots

    level = height(root) - 1
    for axis in cast("frozenset[nodes.Index]", vars(root)["uflx.indices"]):
        if is_bound(axis) and cast("Bound", axis.label[0]).level <= level:
            raise SlotConflict("outer index needs a fresh name")

    mapping = {}
    for i, name in enumerate(template(root).bound()):
        target = index((Bound(level, i),))
        if target is not name:
            mapping[name] = target

    return cast("_T", fill_slots(root, mapping))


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
                raise SlotConflict("bound slot outside its scope")

        # A previously closed binder can be shared unchanged unless we bind
        # one of its free names. Include names from spaces and domains here.
        known = cast("frozenset[Name] | None", vars(node).get("uflx.free_names"))

        if known is not None and all(name not in known for name, _ in outer):
            free.update(known)
            return node

        inner = outer
        names = template(node).bound()

        if names != ():
            level = height(node) - 1

            # Keep only bindings visible in this subtree so shared bodies can
            # reuse work under unrelated declarations.
            inherited = tuple((k, v) for k, v in outer if not bound_in(k, node) and occurs(k, node))
            local: list[tuple[Name, Name]] = []

            for i, name in enumerate(names):
                label = (Bound(level, i),)
                if isinstance(name, nodes.Index):
                    local.append((name, index(label)))
                else:
                    # A slot's space can refer to an outer coordinate field.
                    yield name.space, outer
                    space = done[name.space, outer]
                    assert isinstance(space, nodes.AbstractSpace)
                    local.append((name, function(space, label)))

            inner = inherited + tuple(local)

        changes = {}

        for field in nonlabels(node):
            inside = names != () and field in node.scope
            bindings = inner if inside else outer
            value = construction_field(template(node), field)

            for child in construction_nodes(value):
                yield child, bindings

            mapped = map_construction(value, lambda child: done[child, bindings])
            if mapped is not value:
                changes[field] = mapped

        result = rebuild_fields(template(node), changes) if len(changes) != 0 else node
        assert isinstance(result, Base)

        if isinstance(result, Name):
            free.add(result)

        return result

    result = resolve((root, ()), visit, done)
    if result.scope != ():
        vars(result)["uflx.free_names"] = frozenset(free)

    return cast("_T", result)
