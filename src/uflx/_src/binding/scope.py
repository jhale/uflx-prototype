# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Inspect a scope with open_scope or supply its arguments with instantiate.

Opening gives an algorithm fresh variables. Instantiating works directly on
the stored body and only opens declarations that could capture an input.
"""

from __future__ import annotations

from collections.abc import Mapping
from itertools import count
from typing import TypeAlias, TypeVar, cast, final

from .. import nodes, types
from ..algorithms.reconstruction import map_fields
from ..algorithms.rewriting import complete_family, promote
from ..nodes.arguments import argument_pairs
from ..nodes.forms import entry_function, entry_space
from ..nodes.validation import admissible, free_indices_for_entry, merge_indices
from ..types import Construction


def binding_signature(node: nodes.Base) -> tuple[Construction, ...]:
    """Ordered function spaces or index extents, independent of binder labels."""
    if node.scope == ():
        return ()
    if isinstance(node, nodes.ComponentTensor):
        # Explicit repetition extents also contribute construction dependencies.
        return node.value_shape
    if isinstance(node, nodes.IndexSum):
        extents = dict(node.expression.free_indices)
        return tuple(extents[i] for i in node.indices)
    return tuple(name.space for name in node.bound() if isinstance(name, nodes.Function))


_Inputs: TypeAlias = tuple[types.Argument[nodes.AbstractExpression] | nodes.Index | int | None, ...]
_T = TypeVar("_T", bound=nodes.Base)
_openings = count()


@final
class Local(nodes.Base):
    """Private names live for one opening and cannot equal a user's label."""

    identifier = "uflx.Local"
    opening: int
    position: int


def open_scope(binder: _T) -> _T:
    """Expose the outer variables as fresh names. Close again with .canonical.

    Only the body and declarations change. In particular the point and
    direction of a derivative are outside the variable's scope.
    """
    from .substitution import fill_slots

    if binder.scope == ():
        raise TypeError("expected a binding expression")
    closed = binder.canonical
    frame = next(_openings)
    names: dict[nodes.Base, nodes.Base] = {}
    for i, name in enumerate(closed.bound()):
        label = (Local(frame, i),)
        names[name] = (
            nodes.Index(label)
            if isinstance(name, nodes.Index)
            else nodes.Function(name.space, label)
        )
    return cast("_T", map_fields(closed, lambda n: fill_slots(n, names), closed.scope))


def evaluate_metadata(node: _T, points: Mapping[nodes.Function, nodes.AbstractExpression]) -> _T:
    """Evaluate mesh-dependent spaces and domains left intact by value substitution."""
    from .occurrence import occurs
    from .substitution import fill_slots

    active = {v: p for v, p in points.items() if occurs(v, node)}
    return cast("_T", fill_slots(node, active)) if len(active) != 0 else node


def instantiate(
    binder: nodes.Form | nodes.DirectionalDerivative | nodes.ComponentTensor | nodes.IndexSum,
    values: _Inputs,
) -> nodes.AbstractExpression:
    """Supply values simultaneously. None keeps a whole form argument open."""
    from .substitution import fill_slots

    scope = binder.canonical
    if isinstance(scope, nodes.Form):
        return _apply_form(scope, values)

    names = scope.bound()
    if len(values) != len(names):
        raise ValueError("expected one value per bound slot")
    replacements: dict[nodes.Base, nodes.Base | int] = {}
    extents = dict(scope.expression.free_indices)
    for name, value in zip(names, values, strict=True):
        if isinstance(name, nodes.Index):
            if not isinstance(value, (nodes.Index, int, nodes.AbstractExpression)):
                raise TypeError("expected an index entry")
            _ = free_indices_for_entry(value, extents[name])
            replacements[name] = value
        else:
            if not isinstance(value, nodes.AbstractExpression):
                raise TypeError("expected a function value")
            admissible(name.space, value, pointwise_parameters=True)
            replacements[name] = promote(name, value)
    body = fill_slots(scope.expression, replacements)
    assert isinstance(body, nodes.AbstractExpression)
    return body


def _apply_form(scope: nodes.Form, values: _Inputs) -> nodes.AbstractExpression:
    """Match grouped arguments before filling the underlying function slots."""
    from .substitution import fill_slots, freshen

    if len(values) != len(scope.arguments):
        raise ValueError("expected one value per form argument")
    if None in values:
        # A retained declaration must stay distinct from inserted arguments.
        scope = freshen(scope, tuple(v for v in values if v is not None))

    indices = scope.free_indices
    remaining = []
    replacements: dict[nodes.Function, nodes.AbstractExpression] = {}
    for entry, value in zip(scope.arguments, values, strict=True):
        if value is None:
            remaining.append(entry)
            continue
        if isinstance(value, nodes.Index | int):
            raise TypeError("expected a function value")
        admissible(entry_space(entry), value)
        for member, supplied in argument_pairs(entry, value):
            name = entry_function(member)
            supplied = promote(name, supplied)
            indices = merge_indices(indices, supplied.free_indices)
            replacements[name] = (
                nodes.Conjugate(supplied) if isinstance(member, nodes.Conjugate) else supplied
            )
    body = fill_slots(scope.expression, replacements)
    assert isinstance(body, nodes.AbstractExpression)
    body = complete_family(indices, body)
    return nodes.Form(body, tuple(remaining)).canonical if len(remaining) != 0 else body
