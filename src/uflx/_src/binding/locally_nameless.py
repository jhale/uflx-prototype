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
from ..algorithms.reconstruction import map_construction, rebuild_fields
from ..algorithms.rewriting import promote
from ..algorithms.scheduler import resolve
from ..nodes.base import Base, construction_field
from ..nodes.structure import construction_nodes
from ..nodes.validation import admissible
from .matching import nonlabels
from .occurrence import bound_in, occurs

Name: TypeAlias = nodes.Function | nodes.Index
_Bindings: TypeAlias = tuple[tuple[Name, Base], ...]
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


def _rewrite(root: Base, replacements: _Bindings) -> Base:
    """Close declarations and simultaneously fill the given names."""
    done: dict[_Request, Base] = {}

    def visit(request: _Request) -> Generator[_Request, None, Base]:
        node, level, outer = request
        if isinstance(node, Name):
            for name, target in outer:
                if name is node:
                    # A local reference already has its address. An inserted
                    # expression gets its own binders at the insertion level.
                    if isinstance(target, Name) and is_bound(target):
                        return target
                    yield target, level, ()
                    return done[target, level, ()]
            if is_bound(node):
                raise ValueError("bound slot outside its scope")

        inner = outer
        names = node.bound()
        if names != ():
            # Keep only bindings visible in this subtree so shared bodies can
            # reuse work under unrelated declarations.
            inherited = tuple((k, v) for k, v in outer if not bound_in(k, node) and occurs(k, node))
            local: list[tuple[Name, Base]] = []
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

        if len(changes) == 0:
            return node
        result = rebuild_fields(node, changes)
        assert isinstance(result, Base)
        return result

    return resolve((root, 0, replacements), visit, done)


def abstract(expression: _T) -> _T:
    """Give all binders canonical names. Binder-free subgraphs retain their identity."""
    return cast("_T", _rewrite(expression, ()))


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
    return _rewrite(term, tuple((k, _value(k, v)) for k, v in mapping.items()))


def instantiate(
    scope: nodes.Form | nodes.IndexSum | nodes.ComponentTensor | nodes.DirectionalDerivative,
    values: tuple[Base, ...],
) -> nodes.AbstractExpression:
    """Open one binder with one value per variable, in flat declaration order."""
    names = scope.bound()
    if len(values) != len(names):
        raise ValueError("expected one value per bound slot")
    pointwise = isinstance(scope, nodes.DirectionalDerivative)
    pairs = tuple(
        (name, _value(name, value, pointwise_parameters=pointwise))
        for name, value in zip(names, values, strict=True)
    )
    result = _rewrite(scope.expression, pairs)
    assert isinstance(result, nodes.AbstractExpression)
    return result
