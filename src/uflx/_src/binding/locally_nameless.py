# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Canonicalise binders inside ordinary UFLx graphs.

An address is a de Bruijn level (counted from the root) and a slot. The same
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
_Request: TypeAlias = tuple[Base, int, _Bindings]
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


def _close(root: Base, start: int = 0) -> Base:
    """Give each declaration and its references the same address."""
    done: dict[_Request, Base] = {}

    def visit(request: _Request) -> Generator[_Request, None, Base]:
        node, level, outer = request
        if isinstance(node, Name):
            for name, target in outer:
                if name is node:
                    return target
            if is_bound(node) and cast("Bound", node.label[0]).level >= start:
                raise _LooseSlot("bound slot outside its scope")

        inner = outer
        names = node.bound()
        if names != ():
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
                    yield name.space, level, outer
                    space = done[name.space, level, outer]
                    assert isinstance(space, nodes.AbstractFunctionSpace)
                    local.append((name, nodes.Function(space, label)))
            inner = inherited + tuple(local)

        changes = {}
        for field in nonlabels(node):
            inside = names != () and field in node.scope
            bindings = inner if inside else outer
            depth = level + 1 if inside else level
            value = construction_field(node, field)
            for child in construction_nodes(value):
                yield child, depth, bindings
            mapped = map_construction(value, lambda child: done[child, depth, bindings])
            if mapped is not value:
                changes[field] = mapped

        result = rebuild_fields(node, changes) if len(changes) != 0 else node
        assert isinstance(result, Base)
        if isinstance(result, nodes.Form):
            # Opening a nested form requires unique addresses, regardless of
            # the level at which they start. Avoid re-closing a forwarded chain.
            vars(result)["uflx.closed"] = True
        return result

    return resolve((root, start, ()), visit, done)


def abstract(expression: _T) -> _T:
    """Give all binders canonical names. Binder-free subgraphs retain their identity."""
    return cast("_T", _close(expression))


def canonical(expression: _T) -> _T:
    """Normalise once per graph, keeping detached references free."""
    memo = vars(expression)
    if "uflx.canonical" not in memo:
        try:
            result = abstract(expression)
        except _LooseSlot:
            # A body taken from another canonical graph may refer to its
            # ancestors. Start above those addresses to avoid capturing them.
            levels = (
                cast("Bound", name.label[0]).level
                for name in walk_graph((expression,), dependencies_without_labels)
                if isinstance(name, Name) and is_bound(name) and occurs(name, expression)
            )
            result = cast("_T", _close(expression, max(levels) + 1))
        # A self-reference would keep the weakly interned graph alive.
        memo["uflx.canonical"] = None if result is expression else result
        vars(result)["uflx.canonical"] = None
    cached = cast("_T | None", memo["uflx.canonical"])
    return expression if cached is None else cached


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
    return _fill(term.canonical, values).canonical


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
    result = _fill(closed.expression, slots)
    assert isinstance(result, nodes.AbstractExpression)
    return result.canonical


def open_form(
    form: nodes.Form,
    replacements: Mapping[nodes.Function, nodes.AbstractExpression],
    retained: frozenset[nodes.Function],
) -> nodes.AbstractExpression:
    """Supply checked values simultaneously, restoring the remaining selectors."""
    if not any(occurs(name, form.expression) for name in replacements):
        return form.expression
    scope = form if "uflx.closed" in vars(form) else form.canonical
    slots: dict[Base, Base] = {
        slot: replacements.get(name, name)
        for slot, name in zip(scope.bound(), form.bound(), strict=True)
    }
    result = _fill(scope.expression, slots, retained)
    assert isinstance(result, nodes.AbstractExpression)
    return result


def _fill(
    body: Base, done: dict[Base, Base], retained: frozenset[nodes.Function] = frozenset()
) -> Base:
    """Replace slots in a canonical body in one bottom-up pass.

    Every slot already identifies its declaration. Seeding the traversal
    with the supplied values keeps them opaque, even during swaps.
    """

    def visit(node: Base) -> Generator[Base, None, Base]:
        yield from dependencies_without_labels(node)
        result = map_fields(node, done.__getitem__, nonlabels(node))
        assert isinstance(result, Base)
        if isinstance(result, nodes.Function) and result in retained:
            # Rebuilding a mesh can give a free field the name of a retained slot.
            raise ValueError(
                "partial would capture a retained argument; rebind it explicitly first"
            )
        return result

    return resolve(body, visit, done)
