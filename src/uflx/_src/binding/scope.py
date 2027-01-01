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

from collections.abc import Mapping
from typing import TypeAlias, TypeVar, cast, final, overload
from uuid import uuid4

from .. import nodes, types
from ..algorithms.completion import complete_family, promote
from ..algorithms.reconstruction import map_construction
from ..arithmetic import conjugate
from ..forms import operator, variable
from ..indices import index
from ..nodes.arguments import argument_pairs
from ..nodes.base import construction_field, template
from ..nodes.forms import entry_space, entry_variable
from ..nodes.validation import admissible, free_indices_for_entry, merge_indices
from ..types import Construction


def binding_signature(node: nodes.Base) -> tuple[Construction, ...]:
    """Ordered function spaces or index extents, independent of binder labels."""
    if node.scope == ():
        return ()

    if isinstance(node, nodes.ComponentTensor | nodes.IndexSum):
        return node.extents

    return tuple(name.space for name in template(node).bound() if isinstance(name, nodes.Variable))


_Inputs: TypeAlias = tuple[types.Argument[nodes.AbstractExpression] | nodes.Index | int, ...]
_T = TypeVar("_T", bound=nodes.Base)


@final
class Local(nodes.Base):
    """Private names live for one opening and cannot equal a user's label."""

    identifier = "uflx.Local"
    opening: int
    position: int


_Opening: TypeAlias = types.OpenOperator | types.OpenAxes | types.OpenDerivative


@overload
def open_scope(binder: nodes.Operator) -> types.OpenOperator: ...


@overload
def open_scope(binder: nodes.IndexSum | nodes.ComponentTensor) -> types.OpenAxes: ...


@overload
def open_scope(binder: nodes.DirectionalDerivative) -> types.OpenDerivative: ...


def open_scope(binder: types.Binder) -> _Opening:
    """Return a body and its declarations with fresh names for each call.

    Use the node's cached ``opened`` view for inspection. Pass both fields
    of a fresh view to ``operator``, ``index_sum`` or ``component_tensor`` to close it.
    For ``directional_derivative``, also pass the original point and direction.
    Both lie outside the variable's scope.

    **Simple** — Inspect an operator using the same name in the declaration and body.

    >>> from uflx.binding import open_scope
    >>> from uflx.forms import operator, variable
    >>> from uflx.spaces import euclidean_space
    >>> x = variable("x", euclidean_space())
    >>> view = open_scope(operator(x * x, x))
    >>> (v,) = view.arguments
    >>> view.body is v * v
    True

    **Advanced** — Put a name from one opening back into the original operator.

    >>> from uflx.binding import open_scope, value_substitution
    >>> from uflx.forms import apply, operator, variable
    >>> from uflx.spaces import euclidean_space
    >>> x, y = (variable(c, euclidean_space()) for c in "xy")
    >>> f = operator(x * y, x)
    >>> (v,) = open_scope(f).arguments
    >>> from uflx.passes import expand_applications
    >>> expand_applications(apply(value_substitution({y: v})(f), x)) is x * v
    True
    """
    fields = open_fields(binder)
    return type(binder.canonical)._make(fields)


def open_fields(binder: nodes.Base) -> tuple[Construction, ...]:
    """Open the body and declarations together without rebuilding the binder."""
    from .substitution import fill_slots

    if binder.scope == ():
        raise TypeError("expected a binding expression")

    closed = template(binder)

    # A variable saved by another process must also stay free after unpickling.
    frame = uuid4().int
    names: dict[nodes.Base, nodes.Base] = {}

    for i, name in enumerate(closed.bound()):
        label = (Local(frame, i),)
        names[name] = index(label) if isinstance(name, nodes.Index) else variable(label, name.space)

    return tuple(
        map_construction(construction_field(closed, field), lambda n: fill_slots(n, names))
        for field in closed.scope
    )


def evaluate_metadata(node: _T, points: Mapping[nodes.Variable, nodes.AbstractExpression]) -> _T:
    """Evaluate mesh-dependent spaces and domains left intact by value substitution."""
    from .occurrence import occurs
    from .substitution import fill_slots

    active = {v: p for v, p in points.items() if occurs(v, node)}
    return cast("_T", fill_slots(node, active)) if len(active) != 0 else node


def instantiate(
    binder: types.Binder,
    values: _Inputs,
) -> nodes.AbstractExpression:
    """Supply values simultaneously. An empty tuple keeps a whole operator argument open."""
    from .substitution import fill_slots

    # Family completion can construct new binders around a partial result.
    # Keep retained arguments as ordinary names until the final operator is closed.
    if isinstance(binder, nodes.Operator):
        view = open_scope(binder) if () in values else binder.canonical
        return _apply_operator(view, values, binder.target)

    scope = template(binder)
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
                raise TypeError("expected a value for a bound variable")

            admissible(name.space, value, pointwise_parameters=True)
            replacements[name] = promote(name, value)

    body = fill_slots(scope.opened.body, replacements)
    assert isinstance(body, nodes.AbstractExpression)
    return body


def _apply_operator(
    scope: types.OpenOperator, values: _Inputs, target: nodes.AbstractSpace | tuple[()]
) -> nodes.AbstractExpression:
    """Match grouped arguments before filling the underlying variable slots."""
    from .substitution import fill_slots

    if len(values) != len(scope.arguments):
        raise ValueError("expected one value per operator argument")

    indices = scope.body.free_indices
    remaining = []
    replacements: dict[nodes.Variable, nodes.AbstractExpression] = {}

    for entry, value in zip(scope.arguments, values, strict=True):
        if value == ():
            remaining.append(entry)
            continue

        if isinstance(value, nodes.Index | int):
            raise TypeError("expected a value for a bound variable")

        admissible(entry_space(entry), value)

        for member, supplied in argument_pairs(entry, value):
            name = entry_variable(member)
            supplied = promote(name, supplied)
            indices = merge_indices(indices, supplied.free_indices)
            replacements[name] = (
                conjugate(supplied) if isinstance(member, nodes.Conjugate) else supplied
            )

    body = fill_slots(scope.body, replacements)
    assert isinstance(body, nodes.AbstractExpression)

    body = complete_family(indices, body)

    if len(remaining) != 0:
        return operator(body, *remaining, target=target)

    return body
