# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Capture-avoiding substitution and renaming of bound declarations."""

from __future__ import annotations

from collections.abc import Generator, Iterable, Mapping, Sequence
from functools import cache
from typing import TYPE_CHECKING, Literal, TypeVar, cast, overload

from ..nodes import (
    AbstractExpression,
    Base,
    ComponentTensor,
    Conjugate,
    Form,
    Function,
    Index,
    IndexSum,
    Zero,
)
from ..nodes.arguments import argument_pairs, binding_name
from ..nodes.base import construction_field
from ..nodes.structure import construction_nodes, nodes_in, operands
from ..typing.nodes import BindingEntry, Construction, FormEntry, Renames
from .binding import binding_signature, scoped_body_fields
from .occurrence import bound_in, occurs
from .traversal import map_construction, map_fields, rebuild, resolve

if TYPE_CHECKING:
    from ..typing.nodes import Extent


_T = TypeVar("_T", bound=Base)
_K = TypeVar("_K", bound=Base)
_Replacement = TypeVar("_Replacement", bound=Construction)
_Entry = TypeVar("_Entry", bound="BindingEntry")
_IndexBinder = TypeVar("_IndexBinder", ComponentTensor, IndexSum)

_Match = tuple[Base, frozenset[Base]]
_Request = tuple[Base, frozenset[Base], Renames]


def _rename(node: Base, name: Index | Function, avoid: Sequence[Construction]) -> Index | Function:
    # The label refers to the bound operands and to avoid, never to the binding node.
    label = _renamed_label(node, name, avoid)
    if isinstance(name, Index):
        return type(name)(label)
    return Function(name.space, label)


def _fresh_names(node: Base, avoid: Sequence[Construction]) -> Renames:
    return tuple(
        (name, _rename(node, name, avoid))
        for name in node.bound()
        if any(occurs(name, replacement) for replacement in avoid)
    )


def freshen(node: _T, avoid: Sequence[Construction]) -> _T:
    renames = _fresh_names(node, avoid)
    return _rename_scope(node, dict(renames)) if renames != () else node


def _rename_scope(node: _T, renames: Mapping[_K, Construction]) -> _T:
    return cast(
        "_T", map_fields(node, lambda child: substitute(child, renames, mode="rename"), node.scope)
    )


def rename_bound(node: _T, renames: Mapping[Index | Function, Index | Function]) -> _T:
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
        if isinstance(old, Function) and isinstance(new, Function) and old.space != new.space:
            raise ValueError("renaming must preserve parameter spaces")

        if new not in names and any(
            occurs(new, child) for child in operands(node, scoped_body_fields(node))
        ):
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
def rebind(binder: Form, mapping: Mapping[FormEntry, FormEntry]) -> Form: ...


@overload
def rebind(binder: _IndexBinder, mapping: Mapping[Index, Index]) -> _IndexBinder: ...


def rebind(
    binder: AbstractExpression, mapping: Mapping[_Entry, BindingEntry]
) -> Form | ComponentTensor | IndexSum:
    """Rename complete declarations simultaneously, preserving grouping and conjugation."""
    if not isinstance(binder, Form | ComponentTensor | IndexSum):
        raise TypeError("rebind requires an explicit Form, ComponentTensor or IndexSum")
    if len(mapping) == 0:
        return binder

    entries = binder.binding_entries()
    renames: dict[Index | Function, Index | Function] = {}
    declarations: Iterable[tuple[BindingEntry, BindingEntry]] = mapping.items()
    for source, target in declarations:
        if source not in entries:
            raise ValueError("unknown bound declaration")

        for old, new in argument_pairs(source, target):
            if isinstance(old, Conjugate) != isinstance(new, Conjugate):
                raise ValueError("rebind must preserve conjugation")
            renames[binding_name(old)] = binding_name(new)

    return rename_bound(binder, renames)


def _zero_free_indices(mapped: Construction) -> tuple[tuple[Index, Extent], ...]:
    from ..nodes.validation import free_indices_for_entry, merge_indices

    # Zero's free-index signature changes when an index is selected or gathered.
    groups = []
    for entry, extent in cast("tuple[tuple[Construction, Extent], ...]", mapped):
        if not (type(entry) is int or isinstance(entry, Index | AbstractExpression)):
            raise TypeError("replacement of an index must be an index entry")
        groups.append(free_indices_for_entry(entry, extent))
    return merge_indices(*groups)


def substitute(
    node: Base,
    mapping: Mapping[_K, Construction],
    *,
    mode: Literal["replace", "rename", "apply", "values", "operands"] = "replace",
    retained: frozenset[Function] = frozenset(),
) -> Construction:
    """Match on the original graph and rebuild with capture-avoiding binder names.

    Partial application keeps its retained slots fixed. Report a newly rebuilt
    function with one of those identities if it is free in the resulting body.
    """
    replacements: dict[Base, Construction] = dict(
        sorted(mapping.items(), key=lambda pair: pair[0].digest)
    )
    empty: frozenset[Base] = frozenset()

    construction = mode not in ("values", "operands")

    def fields(node: Base) -> tuple[str, ...]:
        if construction:
            return node.argument_names
        return node.operand_fields(fixed_geometry=mode == "values")

    def fixed_label(node: Base, field: str) -> bool:
        return (
            mode == "rename"
            or (mode == "apply" and not isinstance(node, Index))
            or _is_renamed_label(construction_field(node, field))
        )

    reachable: dict[tuple[Base, Base], bool] = {}

    @cache
    def children(node: Base) -> tuple[Base, ...]:
        selected = tuple(
            field
            for field in node.argument_names
            if field not in node.labels or not fixed_label(node, field)
        )
        return nodes_in(node, selected)

    def contains(query: tuple[Base, Base]) -> Generator[tuple[Base, Base], None, bool]:
        node, key = query
        if node == key:
            return True
        for child in children(node):
            yield child, key
            if reachable[child, key]:
                return True
        return False

    def visible(node: Base, key: Base) -> bool:
        # A scoped key can distinguish two visits only if the subtree can use it.
        return not bound_in(key, node) and resolve((node, key), contains, reachable)

    @cache
    def eligible(node: Base, keys: frozenset[Base]) -> frozenset[Base]:
        return frozenset(key for key in keys if visible(node, key))

    matched: dict[_Match, frozenset[Base]] = {}

    def matches(query: _Match) -> Generator[_Match, None, frozenset[Base]]:
        # A whole-node match masks its children. Label contents never add free occurrences.
        node, keys = query
        if node in keys:
            return frozenset((node,))

        found: set[Base] = set()
        for field in fields(node):
            active = eligible(node, keys) if field in node.scope else keys
            if len(active) == 0 or field in node.labels:
                continue

            for child in operands(node, (field,)):
                yield child, active
                found.update(matched[child, active])

        return frozenset(found)

    done: dict[_Request, Construction] = {}
    # Keep the original identity as well as the rebuilt one. A declaration's
    # own occurrences may acquire its new space without becoming free data.
    introduced: dict[_Request, set[tuple[Function, Function]]] = {}

    def function_renames(
        node: Base, keys: frozenset[Base], scoped: Renames, avoid: tuple[Construction, ...]
    ) -> Generator[_Request, None, Renames]:
        names = tuple(name for name in node.bound() if isinstance(name, Function))
        if names == ():
            return scoped

        body = tuple(operands(node, scoped_body_fields(node)))
        occupied: set[Function] = set()
        for child in body:
            yield child, keys, scoped
            occupied.update(
                new for old, new in introduced.get((child, keys, scoped), ()) if old not in names
            )

        targets = []
        for name in names:
            yield name, keys, scoped
            target = done[name, keys, scoped]
            assert isinstance(target, Function)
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
                or (target is not name and occurs(target, (*body, *avoid)))
            ):
                extra.append((name, _rename(node, name, (target, *avoid))))
            occupied.add(target)
        return scoped + tuple(extra)

    def scope_renames(
        node: Base, keys: frozenset[Base], renames: Renames
    ) -> Generator[_Request, None, Renames]:
        inherited = tuple(pair for pair in renames if visible(node, pair[0]))

        scoped_fields = tuple(field for field in fields(node) if field in node.scope)
        # Track surviving free indices alongside substitution keys. A match for
        # a whole expression masks the indices in its original operands.
        binder = node if construction and isinstance(node, ComponentTensor | IndexSum) else None
        free = tuple(i for i, _ in binder.free_indices) if binder is not None else ()
        probes = keys.union(free)
        used: set[Base] = set()
        for child in operands(node, scoped_fields):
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
        additional: list[tuple[Index, Index | Function]] = []
        existing = dict(scoped)
        for index in binder.indices:
            target = done[index, keys, scoped]
            assert isinstance(target, Index)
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
        changes: dict[str, Construction] = {}
        free: set[tuple[Function, Function]] = set()
        scoped: set[tuple[Function, Function]] = set()
        for field in node.argument_names:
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

        if isinstance(node, Zero):
            changes["free_indices"] = _zero_free_indices(changes["free_indices"])
        result = rebuild(node, **changes)
        if isinstance(node, Function) and isinstance(result, Function) and result is not node:
            free.add((node, result))
        if len(scoped) > 0:
            assert isinstance(result, Base)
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


def replace(e: Base, mapping: Mapping[_K, Construction]) -> Construction:
    """Substitute simultaneously through construction dependencies, respecting binding."""
    return substitute(e, mapping)


def at_point(
    node: AbstractExpression, mapping: Mapping[Function, AbstractExpression]
) -> AbstractExpression:
    """Evaluate the same operands that the differential checks for dependence."""
    return cast("AbstractExpression", substitute(node, mapping, mode="operands"))


@overload
def substitute_values(
    node: AbstractExpression, mapping: Mapping[Index, Construction]
) -> AbstractExpression: ...


@overload
def substitute_values(
    node: AbstractExpression, mapping: Mapping[_K, _Replacement]
) -> AbstractExpression | _Replacement: ...


def substitute_values(node: AbstractExpression, mapping: Mapping[_K, Construction]) -> Construction:
    """Substitute through expression values, preserving binding, geometry and identity metadata."""
    return substitute(node, mapping, mode="values")


def _renamed_label(
    node: Base, name: Base, avoid: Sequence[Construction]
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
