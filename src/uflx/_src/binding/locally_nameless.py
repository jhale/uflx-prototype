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

from collections.abc import Generator, Mapping
from typing import TypeAlias, TypeVar, cast, final

from .. import nodes
from ..algorithms.reconstruction import map_construction, map_fields, rebuild_fields
from ..algorithms.rewriting import promote
from ..algorithms.scheduler import resolve
from ..algorithms.traversal import walk_graph
from ..nodes.base import Base, construction_field
from ..nodes.structure import construction_nodes, dependencies_without_labels
from ..nodes.validation import admissible
from .matching import nonlabels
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


def is_bound(name: Name) -> bool:
    return (
        isinstance(name.label, tuple) and len(name.label) == 1 and isinstance(name.label[0], Bound)
    )


class _LooseSlot(ValueError):
    """A reference to a binder outside the given graph."""


def _height(root: Base) -> int:
    """Count nested binders on the longest path, ignoring opaque labels."""
    done: dict[Base, int] = {}

    def visit(node: Base) -> Generator[Base, None, int]:
        cached = vars(node).get("uflx.height")
        if cached is not None:
            return cast("int", cached)
        children = dependencies_without_labels(node)
        yield from children
        height = max((done[child] for child in children), default=0) + bool(node.bound())
        vars(node)["uflx.height"] = height
        return height

    return resolve(root, visit, done)


def _close(root: Base, start: int = 0, *, detached: bool = False) -> Base:
    """Give each declaration and its references the same address."""
    done: dict[_Request, Base] = {}
    free: set[Name] = set()

    def visit(request: _Request) -> Generator[_Request, None, Base]:
        node, outer = request
        if isinstance(node, Name):
            for name, target in outer:
                if name is node:
                    return target
            if is_bound(node):
                # Detached bodies normally refer to higher enclosing levels.
                # Only a collision with a local level requires a second pass.
                level = cast("Bound", node.label[0]).level
                if level >= start and not (detached and level >= _height(root)):
                    raise _LooseSlot("bound slot outside its scope")

        # A previously closed form can be shared unchanged unless we bind
        # one of its free names. Include names from spaces and domains here.
        known = cast("frozenset[Name] | None", vars(node).get("uflx.free_names"))
        if start == 0 and known is not None and all(name not in known for name, _ in outer):
            free.update(known)
            return node

        inner = outer
        names = node.bound()
        if names != ():
            level = start + _height(node) - 1
            # Keep only bindings visible in this subtree so shared bodies can
            # reuse work under unrelated declarations.
            inherited = tuple((k, v) for k, v in outer if not bound_in(k, node) and occurs(k, node))
            local: list[tuple[Name, Name]] = []
            for i, name in enumerate(names):
                label = (Bound(level, i),)
                if isinstance(name, nodes.Index):
                    local.append((name, nodes.Index(label)))
                else:
                    # A slot's space can refer to an outer coordinate field.
                    yield name.space, outer
                    space = done[name.space, outer]
                    assert isinstance(space, nodes.AbstractFunctionSpace)
                    local.append((name, nodes.Function(space, label)))
            inner = inherited + tuple(local)

        changes = {}
        for field in nonlabels(node):
            inside = names != () and field in node.scope
            bindings = inner if inside else outer
            value = construction_field(node, field)
            for child in construction_nodes(value):
                yield child, bindings
            mapped = map_construction(value, lambda child: done[child, bindings])
            if mapped is not value:
                changes[field] = mapped

        result = rebuild_fields(node, changes) if len(changes) != 0 else node
        assert isinstance(result, Base)
        if isinstance(result, Name):
            free.add(result)
        return result

    result = resolve((root, ()), visit, done)
    if start == 0 and isinstance(result, nodes.Form) and not any(map(is_bound, free)):
        vars(result)["uflx.free_names"] = frozenset(free)
    return result


def abstract(expression: _T) -> _T:
    """Give all binders canonical names. Binder-free subgraphs retain their identity."""
    return cast("_T", _close(expression))


def canonical(expression: _T) -> _T:
    """Keep references to enclosing binders free in a detached body."""
    try:
        return cast("_T", _close(expression, detached=True))
    except _LooseSlot:
        return cast("_T", _close(expression, _next_level((expression,))))


def _next_level(roots: tuple[Base, ...]) -> int:
    """Start new slots above every reference to an enclosing binder."""
    levels = (
        cast("Bound", name.label[0]).level
        for name in walk_graph(roots, dependencies_without_labels)
        if isinstance(name, Name) and is_bound(name) and occurs(name, roots)
    )
    return max(levels, default=-1) + 1


def _value(name: Name, value: Base, *, pointwise_parameters: bool = False) -> Base:
    """Check a supplied value against its original variable's static type."""
    if isinstance(value, Name) and is_bound(value):
        raise ValueError("cannot supply a loose slot")
    if isinstance(name, nodes.Index):
        if not isinstance(value, nodes.Index):
            raise TypeError("expected an index")
        return value
    if not isinstance(value, nodes.AbstractExpression):
        raise TypeError("expected a function value")
    admissible(name.space, value, pointwise_parameters=pointwise_parameters)
    return promote(name, value)


def substitute(term: Base, mapping: Mapping[Name, Base]) -> Base:
    """Replace free names simultaneously. Only original occurrences match."""
    if any(is_bound(key) for key in mapping):
        raise ValueError("use instantiate to supply a bound slot")
    values: dict[Base, Base] = {k.canonical: _value(k, v) for k, v in mapping.items()}
    return fill_slots(term.canonical, values).canonical


def instantiate(
    scope: nodes.Form | nodes.IndexSum | nodes.ComponentTensor | nodes.DirectionalDerivative,
    values: tuple[Base, ...],
) -> nodes.AbstractExpression:
    """Open one binder with one value per variable, in flat declaration order."""
    names = scope.bound()
    if len(values) != len(names):
        raise ValueError("expected one value per bound slot")
    pointwise = isinstance(scope, nodes.DirectionalDerivative)
    checked = tuple(
        _value(name, value, pointwise_parameters=pointwise)
        for name, value in zip(names, values, strict=True)
    )
    closed = scope.canonical
    slots: dict[Base, Base] = dict(zip(closed.bound(), checked, strict=True))
    result = fill_slots(closed.expression, slots)
    assert isinstance(result, nodes.AbstractExpression)
    return result.canonical


def closed_form(form: nodes.Form, values: tuple[Base, ...]) -> nodes.Form:
    """Keep the form's declarations distinct from open references in its inputs."""
    start = _next_level(values)
    if start > 0:
        return cast("nodes.Form", _close(form, max(start, _next_level((form,)))))
    return form.canonical


def fill_slots(body: Base, done: dict[Base, Base]) -> Base:
    """Replace slots in a canonical body in one bottom-up pass.

    Every slot already identifies its declaration. Seeding the traversal
    with the supplied values keeps them opaque, even during swaps.
    """

    targets = frozenset(done)

    def visit(node: Base) -> Generator[Base, None, Base]:
        known = cast("frozenset[Name] | None", vars(node).get("uflx.free_names"))
        if known is not None and targets.isdisjoint(known):
            return node
        yield from dependencies_without_labels(node)
        result = map_fields(node, done.__getitem__, nonlabels(node))
        assert isinstance(result, Base)
        return result

    return resolve(body, visit, done)
