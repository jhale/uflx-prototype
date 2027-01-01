# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Simultaneous substitution on graphs with anonymous binders.

A height-preserving value substitution can walk private templates directly.
"""

from __future__ import annotations

from collections.abc import Callable, Generator, Mapping
from dataclasses import Field
from typing import Literal, Protocol, TypeVar, cast, overload

from .. import nodes, types
from ..algorithms.reconstruction import map_construction, rebuild_fields
from ..algorithms.scheduler import resolve
from ..nodes.base import template
from ..nodes.structure import construction_nodes
from ..types import Construction
from . import analysis, locally_nameless

_K = TypeVar("_K", bound=nodes.Base)
_Replacement = TypeVar("_Replacement", bound=Construction, covariant=True)


def _zero_free_indices(mapped: Construction) -> tuple[tuple[nodes.Index, types.Extent], ...]:
    from ..nodes.validation import free_indices_for_entry, merge_indices

    # Zero's free-index signature changes when an index is selected or gathered.
    groups = []

    for entry, extent in cast("tuple[tuple[Construction, types.Extent], ...]", mapped):
        if not (type(entry) is int or isinstance(entry, nodes.Index | nodes.AbstractExpression)):
            raise TypeError("replacement of an index must be an index entry")

        groups.append(free_indices_for_entry(entry, extent))

    return merge_indices(*groups)


def _rewrite_fields(
    node: nodes.Base,
    arguments: tuple[Construction, ...],
    fields: tuple[Field[Construction], ...],
    done: Mapping[nodes.Base, Construction],
) -> Generator[nodes.Base, None, Construction]:
    """Visit selected arguments and rebuild once if any child changed."""
    changes = {}
    for field, value in zip(node.construction_fields, arguments, strict=True):
        if field not in fields:
            continue

        yield from construction_nodes(value)
        mapped = map_construction(value, done.__getitem__)

        if mapped is value:
            continue

        if isinstance(node, nodes.Zero) and field in node.operand_fields:
            mapped = _zero_free_indices(mapped)

        changes[field] = mapped

    if len(changes) == 0:
        return node

    return rebuild_fields(node, changes, arguments=arguments)


def _substitution(
    mapping: Mapping[_K, Construction],
    *,
    fields: Literal["construction", "operands", "lexical"],
    canonical: bool,
    slot_root: nodes.Base | None = None,
) -> Callable[[nodes.Base], Construction]:
    """Replace simultaneously, opening scopes only when names could collide."""
    if len(mapping) == 0:
        return lambda root: root

    # Replacing a symbolic map can change both spaces during discretisation.
    # Its action must still be linear, even after it has been differentiated.
    if fields != "lexical":
        for key, replacement in mapping.items():
            if not isinstance(key, nodes.Variable) or key.argument_spaces == ():
                continue

            if isinstance(replacement, nodes.AbstractExpression):
                from ..linearity import check_multilinear

                check_multilinear(replacement)

    # Inserted values are complete, even if they contain another replacement key.
    done: dict[nodes.Base, Construction] = dict(mapping.items())
    indices = (
        frozenset(mapping)
        if canonical and all(isinstance(key, nodes.Index) for key in mapping)
        else None
    )

    def visit(node: nodes.Base) -> Generator[nodes.Base, None, Construction]:
        # Slot filling may rewrite the root's own declarations, which are not free.
        if indices is not None and node is not slot_root:
            used = analysis.cached_indices(node)
            if used is not None and indices.isdisjoint(used):
                return node

        match fields:
            case "construction":
                selected = node.construction_fields
            case "operands":
                selected = node.operand_fields
            case "lexical":
                selected = node.lexical_fields

        arguments = template(node).construction_arguments if canonical else node.fresh_arguments()
        return (yield from _rewrite_fields(node, arguments, selected, done))

    return lambda root: resolve(root, visit, done)


def fill_slots(body: nodes.Base, values: Mapping[_K, nodes.Base | int]) -> nodes.Base:
    """Fill private slots and metadata directly, preserving labels and enclosing scopes."""
    result = _substitution(values, fields="lexical", canonical=True, slot_root=body)(body)
    assert isinstance(result, nodes.Base)

    # A deeper or shallower replacement can change enclosing slot addresses.
    if result is not body and any(
        analysis.height(name) != analysis.height(value) for name, value in values.items()
    ):
        return locally_nameless.close(result)

    return result


def replace(e: nodes.Base, mapping: Mapping[_K, Construction]) -> Construction:
    """Replace matching parts of a node, including its spaces and domains.

    Apply all replacements simultaneously to the original graph. Bound
    slots are protected and inserted free names stay free.

    **Simple** — Swap two operands in one pass.

    >>> from uflx.arithmetic import num
    >>> from uflx.binding import replace
    >>> a, b = num(2), num(3)
    >>> replace(a / b, {a: b, b: a}) == b / a
    True

    **Advanced** — Rebuild a vector expression in a larger space.

    >>> from uflx.binding import replace
    >>> from uflx.forms import variable
    >>> from uflx.spaces import euclidean_space
    >>> plane, space = euclidean_space(2), euclidean_space(3)
    >>> u = variable("u", plane)
    >>> replace(u + u, {plane: space}).value_shape
    (3,)
    """

    # Structural replacement can change declarations and follows opaque labels.
    return _substitution(mapping, fields="construction", canonical=False)(e)


class _ValueSubstitution(Protocol[_Replacement]):
    @overload
    def __call__(
        self, node: nodes.AbstractExpression, /
    ) -> nodes.AbstractExpression | _Replacement: ...

    @overload
    def __call__(self, node: nodes.Base, /) -> Construction: ...


@overload
def value_substitution(
    mapping: Mapping[nodes.Index, Construction],
) -> _ValueSubstitution[nodes.AbstractExpression]: ...


@overload
def value_substitution(mapping: Mapping[_K, _Replacement]) -> _ValueSubstitution[_Replacement]: ...


def value_substitution(mapping: Mapping[_K, Construction]) -> Callable[[nodes.Base], Construction]:
    """Build a simultaneous substitution of free operands, keeping spaces and labels fixed.

    The returned function takes a snapshot of the mapping and shares intermediate
    results across expressions. Keep it for as long as those results are useful.
    Inserted values are final and their free names stay free under binders.

    **Simple** — Select the same component of two vectors.

    >>> from uflx.binding import value_substitution
    >>> from uflx.forms import variable
    >>> from uflx.spaces import euclidean_space
    >>> from uflx.tensors import index
    >>> u, v = (variable(label, euclidean_space(3)) for label in "uv")
    >>> i = index("i")
    >>> select = value_substitution({i: 1})
    >>> select(u[i]) == u[1] and select(v[i]) == v[1]
    True

    **Advanced** — Insert a free coefficient with the same name as an operator argument.

    >>> from uflx.binding import value_substitution
    >>> from uflx.forms import operator, variable
    >>> from uflx.spaces import euclidean_space
    >>> x, y, z = (variable(name, euclidean_space()) for name in "xyz")
    >>> f = operator(x * y, y)
    >>> result = value_substitution({x: y})(f)
    >>> result is operator(y * z, z)
    True
    """
    # Equal heights preserve enclosing slot addresses. Walking the template then
    # visits each shared node once. Opening every nested scope would repeatedly
    # traverse its body to fill slots, giving quadratic work on a chain of forms.
    stable = all(
        isinstance(value, nodes.Base | int) and analysis.height(key) == analysis.height(value)
        for key, value in mapping.items()
    )

    return _substitution(mapping, fields="operands", canonical=stable)
