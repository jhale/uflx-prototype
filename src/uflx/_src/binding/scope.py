# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Inspect a scope with open_scope or supply its arguments with instantiate.

Opening gives an algorithm fresh variables. Instantiation supplies values
directly to the private template.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import TypeAlias, TypeVar, cast, final, overload
from uuid import uuid4

from .. import nodes, types
from ..algorithms.reconstruction import map_construction
from ..algorithms.rewriting import complete_family, promote
from ..nodes.arguments import argument_pairs
from ..nodes.base import construction_field, template
from ..nodes.forms import entry_function, entry_space
from ..nodes.validation import admissible, free_indices_for_entry, merge_indices
from ..types import Construction


def binding_signature(node: nodes.Base) -> tuple[Construction, ...]:
    """Ordered function spaces or index extents, independent of binder labels."""
    if node.scope == ():
        return ()
    node = template(node)
    if isinstance(node, nodes.ComponentTensor):
        # Explicit repetition extents also contribute construction dependencies.
        return node.value_shape
    if isinstance(node, nodes.IndexSum):
        extents = dict(node.opened.body.free_indices)
        return tuple(extents[i] for i in node.opened.indices)
    return tuple(name.space for name in node.bound() if isinstance(name, nodes.Function))


_Inputs: TypeAlias = tuple[types.Argument[nodes.AbstractExpression] | nodes.Index | int | None, ...]
_T = TypeVar("_T", bound=nodes.Base)


@final
class Local(nodes.Base):
    """Private names live for one opening and cannot equal a user's label."""

    identifier = "uflx.Local"
    opening: int
    position: int


_Binder: TypeAlias = (
    nodes.Form | nodes.ComponentTensor | nodes.IndexSum | nodes.DirectionalDerivative
)
_Opening: TypeAlias = (
    types.OpenForm | types.OpenComponentTensor | types.OpenIndexSum | types.OpenDerivative
)


@overload
def open_scope(binder: nodes.Form) -> types.OpenForm: ...


@overload
def open_scope(binder: nodes.IndexSum) -> types.OpenIndexSum: ...


@overload
def open_scope(binder: nodes.ComponentTensor) -> types.OpenComponentTensor: ...


@overload
def open_scope(binder: nodes.DirectionalDerivative) -> types.OpenDerivative: ...


def open_scope(binder: _Binder) -> _Opening:
    """Return a body and its declarations with fresh names for each call.

    Use the node's cached ``opened`` view for inspection. Pass both fields
    of a fresh view to ``form``, ``index_sum`` or ``component_tensor`` to close it.
    For ``directional_derivative``, also pass the original point and direction.
    Both lie outside the variable's scope.

    **Simple** — Inspect a form using the same name in the declaration and body.

    >>> from uflx.binding import open_scope
    >>> from uflx.forms import form, function
    >>> from uflx.geometry import euclidean_space
    >>> x = function(euclidean_space(), "x")
    >>> view = open_scope(form(x * x, (x,)))
    >>> (v,) = view.arguments
    >>> view.body is v * v
    True

    **Advanced** — Put a name from one opening back into the original form.

    >>> from uflx.binding import open_scope, substitute_values
    >>> from uflx.forms import form, function, partial
    >>> from uflx.geometry import euclidean_space
    >>> x, y = (function(euclidean_space(), c) for c in "xy")
    >>> f = form(x * y, (x,))
    >>> (v,) = open_scope(f).arguments
    >>> partial(substitute_values(f, {y: v}), {0: x}) is x * v
    True
    """
    fields = open_fields(binder)
    return type(template(binder).opened)._make(fields)


def open_fields(binder: nodes.Base) -> tuple[Construction, ...]:
    """Open the body and declarations together without rebuilding the binder."""
    from .substitution import fill_slots

    if binder.scope == ():
        raise TypeError("expected a binding expression")
    closed = template(binder)
    if closed is binder:
        closed = template(binder.canonical)
    # A variable saved by another process must also stay free after unpickling.
    frame = uuid4().int
    names: dict[nodes.Base, nodes.Base] = {}
    for i, name in enumerate(closed.bound()):
        label = (Local(frame, i),)
        names[name] = (
            nodes.Index(label)
            if isinstance(name, nodes.Index)
            else nodes.Function(name.space, label)
        )
    return tuple(
        map_construction(construction_field(closed, field), lambda n: fill_slots(n, names))
        for field in closed.scope
    )


def evaluate_metadata(node: _T, points: Mapping[nodes.Function, nodes.AbstractExpression]) -> _T:
    """Evaluate mesh-dependent spaces and domains left intact by value substitution."""
    from .occurrence import occurs
    from .substitution import fill_slots

    active = {v: p for v, p in points.items() if occurs(v, node)}
    return cast("_T", fill_slots(node, active)) if len(active) != 0 else node


def instantiate(
    binder: _Binder,
    values: _Inputs,
) -> nodes.AbstractExpression:
    """Supply values simultaneously. None keeps a whole form argument open."""
    from .substitution import fill_slots

    # Family completion can construct new binders around a partial result.
    # Keep retained arguments as ordinary names until the final form is closed.
    if isinstance(binder, nodes.Form):
        view = open_scope(binder) if None in values else template(binder.canonical).opened
        return _apply_form(view, values)

    scope = template(binder.canonical)

    names = scope.bound()
    if len(values) != len(names):
        raise ValueError("expected one value per bound slot")
    replacements: dict[nodes.Base, nodes.Base | int] = {}
    extents = dict(scope.opened.body.free_indices)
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
    body = fill_slots(scope.opened.body, replacements)
    assert isinstance(body, nodes.AbstractExpression)
    return _finish(body, replacements.values())


def _apply_form(scope: types.OpenForm, values: _Inputs) -> nodes.AbstractExpression:
    """Match grouped arguments before filling the underlying function slots."""
    from .substitution import fill_slots

    if len(values) != len(scope.arguments):
        raise ValueError("expected one value per form argument")

    indices = scope.body.free_indices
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
    body = fill_slots(scope.body, replacements)
    assert isinstance(body, nodes.AbstractExpression)
    body = complete_family(indices, body)
    if len(remaining) != 0:
        return nodes.Form(body, tuple(remaining)).canonical
    return _finish(body, replacements.values())


def _finish(
    body: nodes.AbstractExpression, values: Iterable[nodes.Base | int]
) -> nodes.AbstractExpression:
    """An inserted binder can change the height of any enclosing declaration."""
    from .locally_nameless import height

    if any(isinstance(v, nodes.Base) and height(v) > 0 for v in values):
        return body.canonical
    return body
