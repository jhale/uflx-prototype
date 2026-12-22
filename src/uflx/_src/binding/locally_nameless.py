# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Experimental scopes for fixed-space UFLx expressions.

Adapt the Bound/Free distinction from Haskell's bound. Each scope stores its
free terms in a tuple. An enclosing scope can map that tuple without entering
the body, shifting indices or inspecting the values it inserts.
"""

from __future__ import annotations

from collections.abc import Callable, Generator, Mapping
from typing import TypeAlias, cast

from .. import nodes
from ..algorithms.reconstruction import map_construction
from ..algorithms.rewriting import promote
from ..algorithms.scheduler import resolve
from ..nodes.base import Base, construction_field
from ..nodes.structure import construction_nodes, nodes_in
from ..nodes.validation import admissible
from ..types import Construction, Extent
from .occurrence import occurs_in_metadata

Name: TypeAlias = nodes.Function | nodes.Index
_Binder: TypeAlias = (
    nodes.Form | nodes.IndexSum | nodes.ComponentTensor | nodes.DirectionalDerivative
)
_constructors: dict[str, Callable[..., Base]] = {
    name: cls
    for name in nodes.__all__
    if isinstance(cls := getattr(nodes, name), type) and issubclass(cls, Base)
}


class Bound(Base):
    """A slot declared by the immediately enclosing scope."""

    identifier = "experiment.Bound"
    slot: int


class Free(Base):
    """A reference to a term in the immediately enclosing environment."""

    identifier = "experiment.Free"
    slot: int


class Operation(Base):
    """Delay construction until all slot references have concrete values."""

    identifier = "experiment.Operation"
    kind: str
    arguments: tuple[Construction, ...]


class Scope(Base):
    """A closed body with explicit arguments and an environment of free terms."""

    identifier = "experiment.Scope"
    kind: str
    signature: tuple[nodes.AbstractFunctionSpace | Extent, ...]
    declaration: Construction
    body: Base
    captures: tuple[Base, ...]
    outside: tuple[Construction, ...]


def _map(term: Base, leaf: Callable[[Base], Base]) -> Base:
    """Map exposed leaves simultaneously, once per shared node."""
    done: dict[Base, Base] = {}

    def visit(node: Base) -> Generator[Base, None, Base]:
        if isinstance(node, Scope):
            yield from node.captures
            yield from construction_nodes(node.outside)
            captures = tuple(done[c] for c in node.captures)
            outside = tuple(map_construction(a, done.__getitem__) for a in node.outside)
            return Scope(node.kind, node.signature, node.declaration, node.body, captures, outside)
        if isinstance(node, Operation):
            yield from construction_nodes(node.arguments)
            args = tuple(map_construction(a, done.__getitem__) for a in node.arguments)
            return Operation(node.kind, args)
        return leaf(node)

    return resolve(term, visit, done)


def _close(node: _Binder, body: Base, outside: tuple[Construction, ...]) -> Scope:
    names = node.bound()
    slots = {name: Bound(i) for i, name in enumerate(names)}
    captures: dict[Name, Free] = {}

    def bind(value: Base) -> Base:
        if isinstance(value, nodes.Function | nodes.Index):
            if value in slots:
                return slots[value]
            if value not in captures:
                captures[value] = Free(len(captures))
            return captures[value]
        return value

    def declare(value: Base) -> Base:
        if isinstance(value, nodes.Conjugate):
            return Operation("Conjugate", (declare(value.operand),))
        return bind(value)

    if any(occurs_in_metadata(name, node.expression) for name in names):
        raise NotImplementedError("a slot occurs in dependent metadata")
    extents = dict(node.expression.free_indices)
    signature = tuple(n.space if isinstance(n, nodes.Function) else extents[n] for n in names)
    (field,) = node.binding_fields
    declaration = map_construction(construction_field(node, field), declare)
    closed = _map(body, bind)
    return Scope(type(node).__name__, signature, declaration, closed, tuple(captures), outside)


def abstract(expression: Base) -> Base:
    """Close all binders, starting with the innermost ones. Keep labels opaque."""
    if isinstance(expression, Bound | Free):
        raise ValueError("cannot insert a loose slot")
    if expression.operand_fields == () and expression.scope == ():
        return expression
    done: dict[Base, Base] = {}

    def visit(node: Base) -> Generator[Base, None, Base]:
        if node.operand_fields == () and node.scope == ():
            return node
        kind = type(node).__name__
        if _constructors.get(kind) is not type(node):
            raise NotImplementedError(f"unsupported extension {kind}")
        yield from nodes_in(node, node.operand_fields)

        def argument(field_value: Construction) -> Construction:
            return map_construction(field_value, done.__getitem__)

        if isinstance(node, _Binder):
            outside = tuple(
                argument(construction_field(node, field))
                for field in node.operand_fields
                if field not in node.scope
            )
            return _close(node, done[node.expression], outside)
        args = tuple(
            argument(value) if field in node.operand_fields else value
            for field, value in zip(
                node.construction_fields, node.construction_arguments, strict=True
            )
        )
        return Operation(kind, args)

    return resolve(expression, visit, done)


def instantiate(scope: Scope, values: tuple[Base, ...]) -> Base:
    """Open one body with one value per variable, in flat declaration order.

    This is lexical opening. Grouping, conjugating arguments and completing
    index families for unused slots belong to form application.
    """
    if len(values) != len(scope.signature):
        raise ValueError("expected one value per bound slot")

    terms = []
    for parameter, value in zip(scope.signature, values, strict=True):
        if isinstance(parameter, nodes.AbstractFunctionSpace):
            if not isinstance(value, nodes.AbstractExpression):
                raise TypeError("expected a function value")
            admissible(parameter, value, pointwise_parameters=scope.kind == "DirectionalDerivative")
            terms.append(abstract(promote(parameter, value)))
        elif isinstance(value, nodes.Index):
            terms.append(value)
        else:
            raise TypeError("expected an index")

    def fill(ref: Base) -> Base:
        if isinstance(ref, Bound):
            return terms[ref.slot]
        if isinstance(ref, Free):
            return scope.captures[ref.slot]
        return ref

    return _map(scope.body, fill)


def substitute(term: Base, mapping: Mapping[Name, Base]) -> Base:
    """Replace free names in a closed term. Insertions are simultaneous."""

    def replace(name: Base) -> Base:
        if not isinstance(name, nodes.Function | nodes.Index) or name not in mapping:
            return name
        value = mapping[name]
        if isinstance(name, nodes.Index) and isinstance(value, nodes.Index):
            return value
        if isinstance(name, nodes.Function) and isinstance(value, nodes.AbstractExpression):
            admissible(name.space, value)
            return abstract(promote(name, value))
        raise TypeError("expected an index pair or a function and its value")

    return _map(abstract(term), replace)


def materialise(term: Base) -> Base:
    """Return to named UFLx, choosing deterministic names only at this boundary.

    The result preserves binding up to alpha equivalence. A caller that needs
    the original public selectors must keep them separately from the scope.
    """
    done: dict[Base, Base] = {}

    def visit(node: Base) -> Generator[Base, None, Base]:
        if isinstance(node, Scope):
            names = tuple(
                nodes.Function(space, ("uflx.rename", "experiment.slot", node.digest, i))
                if isinstance(space, nodes.AbstractFunctionSpace)
                else nodes.Index(("uflx.rename", "experiment.slot", node.digest, i))
                for i, space in enumerate(node.signature)
            )

            def declare(ref: Base) -> Base:
                if isinstance(ref, Operation) and ref.kind == "Conjugate":
                    (slot,) = ref.arguments
                    assert isinstance(slot, Bound)
                    return nodes.Conjugate(cast("nodes.Function", names[slot.slot]))
                assert isinstance(ref, Bound)
                return names[ref.slot]

            declaration = map_construction(node.declaration, declare)
            body = instantiate(node, names)
            yield body
            yield from construction_nodes(node.outside)
            outside = tuple(map_construction(a, done.__getitem__) for a in node.outside)
            return _constructors[node.kind](done[body], declaration, *outside)
        if isinstance(node, Operation):
            yield from construction_nodes(node.arguments)
            args = tuple(map_construction(a, done.__getitem__) for a in node.arguments)
            return _constructors[node.kind](*args)
        if isinstance(node, Bound | Free):
            raise ValueError("slot outside a scope")
        return node

    return resolve(term, visit, done)
