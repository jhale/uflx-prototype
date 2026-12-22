# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Capture-avoiding substitution and renaming of bound declarations."""

from __future__ import annotations

from collections.abc import Generator, Iterable, Mapping, Sequence
from dataclasses import Field
from functools import cache
from typing import TYPE_CHECKING, Literal, TypeAlias, TypeVar, cast, overload

from .. import nodes, types
from ..algorithms.reconstruction import map_construction, map_fields, rebuild_fields
from ..algorithms.scheduler import resolve
from ..nodes.arguments import argument_pairs, binding_name
from ..nodes.base import construction_field
from ..nodes.structure import construction_nodes, nodes_in
from ..types import Construction
from .occurrence import bound_in, occurs
from .scope import binding_signature, scoped_body

if TYPE_CHECKING:
    from ..nodes.expressions import BindingEntry

_T = TypeVar("_T", bound=nodes.Base)
_K = TypeVar("_K", bound=nodes.Base)
_Replacement = TypeVar("_Replacement", bound=Construction)
_Entry = TypeVar("_Entry", bound="BindingEntry")
_IndexBinder = TypeVar("_IndexBinder", nodes.ComponentTensor, nodes.IndexSum)

_Renames: TypeAlias = tuple[tuple[nodes.Base, nodes.Function | nodes.Index], ...]
_Match: TypeAlias = tuple[nodes.Base, frozenset[nodes.Base]]
_Request: TypeAlias = tuple[nodes.Base, frozenset[nodes.Base], _Renames]


def _rename(
    node: nodes.Base, name: nodes.Index | nodes.Function, avoid: Sequence[Construction]
) -> nodes.Index | nodes.Function:
    # The label refers to the bound operands and to avoid, never to the binding node.
    label = _renamed_label(node, name, avoid)
    if isinstance(name, nodes.Index):
        return type(name)(label)
    return nodes.Function(name.space, label)


def _fresh_names(node: nodes.Base, avoid: Sequence[Construction]) -> _Renames:
    return tuple(
        (name, _rename(node, name, avoid))
        for name in node.bound()
        if any(occurs(name, replacement) for replacement in avoid)
    )


def freshen(node: _T, avoid: Sequence[Construction]) -> _T:
    """Rename declarations on this node that would capture free names in avoid."""
    renames = _fresh_names(node, avoid)
    return _rename_scope(node, dict(renames)) if renames != () else node


def _rename_scope(node: _T, renames: Mapping[_K, Construction]) -> _T:
    return cast(
        "_T", map_fields(node, lambda child: substitute(child, renames, mode="rename"), node.scope)
    )


def rename_bound(
    node: _T, renames: Mapping[nodes.Index | nodes.Function, nodes.Index | nodes.Function]
) -> _T:
    """Rename declarations simultaneously, preserving type and lexical scope.

    rebind validates entry grouping and conjugation. This operation
    handles names uniformly, including derivative variables whose evaluation
    point and direction lie outside their scope.
    """
    names = node.bound()
    for old, new in renames.items():
        if old not in names:
            raise ValueError("unknown bound name")
        if type(old) is not type(new):
            raise ValueError("renaming must preserve the kind of bound name")
        if (
            isinstance(old, nodes.Function)
            and isinstance(new, nodes.Function)
            and old.space != new.space
        ):
            raise ValueError("renaming must preserve parameter spaces")

        if new not in names and occurs(new, scoped_body(node)):
            raise ValueError("renaming would capture free data")

    targets = tuple(renames.get(name, name) for name in names)
    if len(set(targets)) != len(targets):
        raise ValueError("renaming would create duplicate bound names")

    signature = binding_signature(node)
    if any(occurs(name, signature) for name in (*names, *targets)):
        raise ValueError("renaming requires independent parameter types")

    result = _rename_scope(node, renames)
    if binding_signature(result) != signature:
        raise ValueError("renaming changed the binding signature")
    return result


@overload
def rebind(
    binder: nodes.Form,
    mapping: Mapping[
        types.Argument[nodes.Function | nodes.Conjugate],
        types.Argument[nodes.Function | nodes.Conjugate],
    ],
) -> nodes.Form: ...


@overload
def rebind(binder: _IndexBinder, mapping: Mapping[nodes.Index, nodes.Index]) -> _IndexBinder: ...


def rebind(
    binder: nodes.AbstractExpression, mapping: Mapping[_Entry, BindingEntry]
) -> nodes.Form | nodes.ComponentTensor | nodes.IndexSum:
    """Rename complete declarations simultaneously, preserving grouping and conjugation."""
    if not isinstance(binder, nodes.Form | nodes.ComponentTensor | nodes.IndexSum):
        raise TypeError("rebind requires an explicit Form, ComponentTensor or IndexSum")
    if len(mapping) == 0:
        return binder

    entries = binder.binding_entries()
    renames: dict[nodes.Index | nodes.Function, nodes.Index | nodes.Function] = {}
    declarations: Iterable[tuple[BindingEntry, BindingEntry]] = mapping.items()
    for source, target in declarations:
        if source not in entries:
            raise ValueError("unknown bound declaration")

        for old, new in argument_pairs(source, target):
            if isinstance(old, nodes.Conjugate) != isinstance(new, nodes.Conjugate):
                raise ValueError("rebind must preserve conjugation")
            renames[binding_name(old)] = binding_name(new)

    return rename_bound(binder, renames)


def _zero_free_indices(mapped: Construction) -> tuple[tuple[nodes.Index, types.Extent], ...]:
    from ..nodes.validation import free_indices_for_entry, merge_indices

    # Zero's free-index signature changes when an index is selected or gathered.
    groups = []
    for entry, extent in cast("tuple[tuple[Construction, types.Extent], ...]", mapped):
        if not (type(entry) is int or isinstance(entry, nodes.Index | nodes.AbstractExpression)):
            raise TypeError("replacement of an index must be an index entry")
        groups.append(free_indices_for_entry(entry, extent))
    return merge_indices(*groups)


def substitute(
    node: nodes.Base,
    mapping: Mapping[_K, Construction],
    *,
    mode: Literal["replace", "rename", "apply", "values"] = "replace",
    retained: frozenset[nodes.Function] = frozenset(),
) -> Construction:
    """Match on the original graph and rebuild with capture-avoiding binder names.

    Partial application keeps its retained slots fixed. Report a newly rebuilt
    function with one of those identities if it is free in the resulting body.
    """
    replacements: dict[nodes.Base, Construction] = dict(
        sorted(mapping.items(), key=lambda pair: pair[0].digest)
    )
    empty: frozenset[nodes.Base] = frozenset()

    construction = mode != "values"

    def fields(node: nodes.Base) -> tuple[Field[Construction], ...]:
        return node.construction_fields if construction else node.operand_fields

    def fixed_label(node: nodes.Base, field: Field[Construction]) -> bool:
        return (
            mode == "rename"
            or (mode == "apply" and not isinstance(node, nodes.Index))
            or _is_renamed_label(construction_field(node, field))
        )

    reachable: dict[tuple[nodes.Base, nodes.Base], bool] = {}

    @cache
    def children(node: nodes.Base) -> tuple[nodes.Base, ...]:
        selected = tuple(
            field
            for field in node.construction_fields
            if field not in node.labels or not fixed_label(node, field)
        )
        return nodes_in(node, selected)

    def contains(
        query: tuple[nodes.Base, nodes.Base],
    ) -> Generator[tuple[nodes.Base, nodes.Base], None, bool]:
        node, key = query
        if node == key:
            return True
        for child in children(node):
            yield child, key
            if reachable[child, key]:
                return True
        return False

    def visible(node: nodes.Base, key: nodes.Base) -> bool:
        # A scoped key can distinguish two visits only if the subtree can use it.
        return not bound_in(key, node) and resolve((node, key), contains, reachable)

    @cache
    def eligible(node: nodes.Base, keys: frozenset[nodes.Base]) -> frozenset[nodes.Base]:
        return frozenset(key for key in keys if visible(node, key))

    matched: dict[_Match, frozenset[nodes.Base]] = {}

    def matches(query: _Match) -> Generator[_Match, None, frozenset[nodes.Base]]:
        # A whole-node match masks its children. Label contents never add free occurrences.
        node, keys = query
        if node in keys:
            return frozenset((node,))

        found: set[nodes.Base] = set()
        for field in fields(node):
            active = eligible(node, keys) if field in node.scope else keys
            if len(active) == 0 or field in node.labels:
                continue

            for child in nodes_in(node, (field,)):
                yield child, active
                found.update(matched[child, active])

        return frozenset(found)

    done: dict[_Request, Construction] = {}
    # Keep the original identity as well as the rebuilt one. A declaration's
    # own occurrences may acquire its new space without becoming free data.
    introduced: dict[_Request, set[tuple[nodes.Function, nodes.Function]]] = {}

    def function_renames(
        node: nodes.Base,
        keys: frozenset[nodes.Base],
        scoped: _Renames,
        avoid: tuple[Construction, ...],
    ) -> Generator[_Request, None, _Renames]:
        names = tuple(name for name in node.bound() if isinstance(name, nodes.Function))
        if names == ():
            return scoped

        body = scoped_body(node)
        yield body, keys, scoped
        occupied = {
            new for old, new in introduced.get((body, keys, scoped), ()) if old not in names
        }

        targets = []
        for name in names:
            yield name, keys, scoped
            target = done[name, keys, scoped]
            assert isinstance(target, nodes.Function)
            targets.append(target)

        # A slot's space can contain free coefficients even if the body never uses the slot.
        spaces = tuple(target.space for target in targets)
        extra = []
        for name, target in zip(names, targets, strict=True):
            # Check both directions: free data can become the declaration, or
            # the declaration can become an existing free or supplied function.
            if (
                target in occupied
                or occurs(target, spaces)
                or (target is not name and occurs(target, (body, *avoid)))
            ):
                extra.append((name, _rename(node, name, (target, *avoid))))
            occupied.add(target)
        return scoped + tuple(extra)

    def scope_renames(
        node: nodes.Base, keys: frozenset[nodes.Base], renames: _Renames
    ) -> Generator[_Request, None, _Renames]:
        inherited = tuple(pair for pair in renames if visible(node, pair[0]))

        scoped_fields = tuple(field for field in fields(node) if field in node.scope)
        # Track surviving free indices alongside substitution keys. A match for
        # a whole expression masks the indices in its original operands.
        binder = (
            node
            if construction and isinstance(node, nodes.ComponentTensor | nodes.IndexSum)
            else None
        )
        free = tuple(i for i, _ in binder.free_indices) if binder is not None else ()
        probes = keys.union(free)
        used: set[nodes.Base] = set()
        for child in nodes_in(node, scoped_fields):
            used.update(resolve((child, probes), matches, matched))

        used_keys = used & keys
        replacements_in_scope = tuple(
            value for key, value in replacements.items() if key in used_keys
        )
        scoped = inherited + _fresh_names(node, replacements_in_scope)
        if binder is None:
            return (yield from function_renames(node, keys, scoped, replacements_in_scope))

        # A rebuilt index label can coincide with a free index, an inserted
        # value's index, or another declaration. Resolve names before rebuilding
        # the body, while their original lexical roles are still distinct.
        surviving = tuple(i for i in free if i in used)
        for index in (*surviving, *binder.indices):
            yield index, keys, scoped

        occupied = {done[index, keys, scoped] for index in surviving}
        additional: list[tuple[nodes.Index, nodes.Index | nodes.Function]] = []
        existing = dict(scoped)
        for index in binder.indices:
            target = done[index, keys, scoped]
            assert isinstance(target, nodes.Index)
            if target in occupied or (
                target is not index and any(occurs(target, v) for v in replacements_in_scope)
            ):
                target = _rename(binder, index, (target, *replacements_in_scope))
            occupied.add(target)
            # Use the declaration's chosen identity even under a nested scope.
            if target is not existing.get(index, index):
                additional.append((index, target))
        return scoped + tuple(additional)

    def visit(request: _Request) -> Generator[_Request, None, Construction]:
        node, keys, renames = request

        # Match the original node before applying any enclosing binder's renames.
        if node in keys:
            return node if node in retained else replacements[node]
        if len(keys) == 0 and renames == ():
            return node

        selected = fields(node)
        inner_keys, inner_renames = keys, renames
        if node.scope != ():
            inner_keys = eligible(node, keys)
            inner_renames = yield from scope_renames(node, inner_keys, renames)

        renamed = dict(renames).get(node)
        changes: dict[Field[Construction], Construction] = {}
        free: set[tuple[nodes.Function, nodes.Function]] = set()
        scoped: set[tuple[nodes.Function, nodes.Function]] = set()
        for field in node.construction_fields:
            if field in node.labels:
                if renamed is not None:
                    changes[field] = renamed.label
                    continue
                if fixed_label(node, field):
                    continue
                # Only substitutions rebuild a label. Lexical renames act on
                # occurrences of the name itself, outside other names' labels.
                field_keys, field_renames = keys, ()
            elif field in node.scope:
                field_keys, field_renames = inner_keys, inner_renames
            else:
                field_keys, field_renames = keys, renames

            if field not in selected:
                # A declaration excluded from value substitution still needs its binder's rename.
                field_keys = empty

            if len(field_keys) == 0 and field_renames == ():
                continue

            value = construction_field(node, field)
            for child in construction_nodes(value):
                dependency = (child, field_keys, field_renames)
                yield dependency
                if len(introduced) > 0 and field not in node.labels:
                    occurrences = scoped if field in node.scope else free
                    occurrences.update(introduced.get(dependency, ()))

            changes[field] = map_construction(
                value, lambda child: done[child, field_keys, field_renames]
            )

        if isinstance(node, nodes.Zero):
            (indices,) = node.operand_fields
            changes[indices] = _zero_free_indices(changes[indices])
        result = rebuild_fields(node, changes)
        if (
            isinstance(node, nodes.Function)
            and isinstance(result, nodes.Function)
            and result is not node
        ):
            free.add((node, result))
        if len(scoped) > 0:
            assert isinstance(result, nodes.Base)
            free.update(
                (old, new)
                for old, new in scoped
                if old not in node.bound() and not bound_in(new, result)
            )
        if len(free) > 0:
            introduced[request] = free
        return result

    # Match the original retained slots as identities without treating them
    # as supplied values when freshening inner binders.
    root = (node, frozenset(replacements).union(retained), ())
    result = resolve(root, visit, done)
    if any(new in retained for _, new in introduced.get(root, ())):
        raise ValueError("partial would capture a retained argument; rebind it explicitly first")
    return result


def replace(e: nodes.Base, mapping: Mapping[_K, Construction]) -> Construction:
    """Replace matching parts of a node, including its spaces and domains.

    Apply all replacements simultaneously to the original graph. Bound
    names are protected, and declarations are renamed when needed to keep
    inserted names free.

    **Simple** — Swap two operands in one pass.

    >>> from uflx.arithmetic import num
    >>> from uflx.binding import replace
    >>> a, b = num(2), num(3)
    >>> replace(a / b, {a: b, b: a}) == b / a
    True

    **Advanced** — Rebuild a vector expression in a larger space.

    >>> from uflx.binding import replace
    >>> from uflx.forms import function
    >>> from uflx.geometry import euclidean_space
    >>> plane, space = euclidean_space((2,)), euclidean_space((3,))
    >>> u = function(plane, "u")
    >>> replace(u + u, {plane: space}).value_shape
    (3,)
    """
    return substitute(e, mapping)


@overload
def substitute_values(
    node: nodes.AbstractExpression, mapping: Mapping[nodes.Index, Construction]
) -> nodes.AbstractExpression: ...


@overload
def substitute_values(
    node: nodes.AbstractExpression, mapping: Mapping[_K, _Replacement]
) -> nodes.AbstractExpression | _Replacement: ...


@overload
def substitute_values(node: nodes.Base, mapping: Mapping[_K, Construction]) -> Construction: ...


def substitute_values(node: nodes.Base, mapping: Mapping[_K, Construction]) -> Construction:
    """Replace free operands together while keeping spaces and labels fixed.

    The replacements may include evaluation points and index values. If an
    inserted name would become bound, the enclosing declaration is renamed.

    **Simple** — Select a vector component by giving its index a value.

    >>> from uflx.binding import substitute_values
    >>> from uflx.forms import function
    >>> from uflx.geometry import euclidean_space
    >>> from uflx.tensors import index
    >>> v = function(euclidean_space((3,)), "v")
    >>> i = index("i")
    >>> substitute_values(v[i], {i: 1}) == v[1]
    True

    **Advanced** — Insert a free coefficient with the same name as a form argument.

    >>> from uflx.binding import alpha_equivalent, substitute_values
    >>> from uflx.forms import form, function
    >>> from uflx.geometry import euclidean_space
    >>> x, y, z = (function(euclidean_space(), name) for name in "xyz")
    >>> f = form(x * y, (y,))
    >>> result = substitute_values(f, {x: y})
    >>> alpha_equivalent(result, form(y * z, (z,)))
    True
    """
    return substitute(node, mapping, mode="values")


def _renamed_label(
    node: nodes.Base, name: nodes.Base, avoid: Sequence[Construction]
) -> tuple[Construction, ...]:
    """Record a capture-avoidance identity without referring to its binding node.

    The scoped operands, original name and ordered avoidance context distinguish
    this renaming. Substitution must subsequently treat the label as fixed.
    """
    body = tuple(construction_field(node, field) for field in node.scope)
    return ("uflx.rename", name, body, tuple(avoid))


def _is_renamed_label(label: Construction) -> bool:
    """Whether a label records a fixed capture-avoidance identity."""
    return isinstance(label, tuple) and label[:1] == ("uflx.rename",)
