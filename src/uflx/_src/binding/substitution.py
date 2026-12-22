# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Capture-avoiding substitution and renaming of bound declarations."""

from __future__ import annotations

from collections.abc import Generator, Iterable, Mapping, Sequence
from dataclasses import Field
from typing import TYPE_CHECKING, NamedTuple, TypeAlias, TypeVar, cast, overload

from .. import nodes, types
from ..algorithms.reconstruction import map_construction, map_fields, rebuild_fields
from ..algorithms.scheduler import resolve
from ..nodes.arguments import argument_pairs, binding_name
from ..nodes.base import construction_field
from ..nodes.structure import construction_nodes
from ..types import Construction
from .matching import Fields, Matches, nonlabels, operand_fields, replacement_fields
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
        "_T",
        map_fields(node, lambda child: substitute(child, renames, fields=nonlabels), node.scope),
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


class _Scope(NamedTuple):
    """Original keys still in scope, and lexical renames made by enclosing binders."""

    keys: frozenset[nodes.Base]
    renames: _Renames = ()


_Request: TypeAlias = tuple[nodes.Base, _Scope]


class _Result(NamedTuple):
    """Track changed free functions so a rebuilt declaration cannot capture them."""

    value: Construction
    introduced: frozenset[tuple[nodes.Function, nodes.Function]] = frozenset()


def substitute(
    node: nodes.Base,
    mapping: Mapping[_K, Construction],
    *,
    fields: Fields = replacement_fields,
    retained: frozenset[nodes.Function] = frozenset(),
) -> Construction:
    """Replace original matches simultaneously. Retained slots must keep their identity."""
    if len(mapping) == 0:
        return node

    substitution = _Substitution(mapping, fields, retained)
    scope = _Scope(frozenset(mapping).union(retained))
    result = resolve((node, scope), substitution.visit, substitution.done)
    if any(new in retained for _, new in result.introduced):
        raise ValueError("partial would capture a retained argument; rebind it explicitly first")
    return result.value


class _Substitution:
    """Share results only between visits with the same lexical scope."""

    def __init__(
        self,
        mapping: Mapping[_K, Construction],
        fields: Fields,
        retained: frozenset[nodes.Function],
    ) -> None:
        # Fresh labels must be independent of the order in which the mapping was built.
        self.replacements: dict[nodes.Base, Construction] = dict(
            sorted(mapping.items(), key=lambda pair: pair[0].digest)
        )
        self.retained = retained
        self.fields = fields
        self.matches = Matches(fields)
        self.done: dict[_Request, _Result] = {}

    def visit(self, request: _Request) -> Generator[_Request, None, _Result]:
        node, outer = request
        # A whole-node match hides its children. Never substitute into an inserted value.
        if node in outer.keys:
            return _Result(node if node in self.retained else self.replacements[node])
        if len(outer.keys) == 0 and outer.renames == ():
            return _Result(node)

        inner = outer
        if node.scope != ():
            inner = yield from self.enter(node, outer)
        return (yield from self.rebuild(node, outer, inner))

    def enter(self, node: nodes.Base, outer: _Scope) -> Generator[_Request, None, _Scope]:
        """Protect declarations and freshen only for values actually inserted here."""
        keys = self.matches.eligible(node, outer.keys)
        inherited = tuple(pair for pair in outer.renames if self.matches.visible(node, pair[0]))
        if len(keys) == 0 and inherited == ():
            return _Scope(keys)

        # A whole-node match can remove an index that would otherwise clash
        # with a rebuilt axis. Probe for surviving indices along with the keys.
        binder = (
            node
            if isinstance(node, nodes.ComponentTensor | nodes.IndexSum)
            and any(field in self.fields(node) for field in node.binding_fields)
            else None
        )
        free = tuple(i for i, _ in binder.free_indices) if binder is not None else ()
        used = self.matches.in_scope(node, keys.union(free))
        avoid = tuple(v for k, v in self.replacements.items() if k in keys and k in used)
        scope = _Scope(keys, inherited + _fresh_names(node, avoid))

        if binder is not None:
            surviving = tuple(i for i in free if i in used)
            return (yield from self.index_scope(binder, scope, avoid, surviving))
        return (yield from self.function_scope(node, scope, avoid))

    def function_scope(
        self, node: nodes.Base, scope: _Scope, avoid: tuple[Construction, ...]
    ) -> Generator[_Request, None, _Scope]:
        """Check both ways a slot and a free function can acquire the same identity."""
        names = tuple(name for name in node.bound() if isinstance(name, nodes.Function))
        if names == ():
            return scope

        body = scoped_body(node)
        yield body, scope
        occupied = {new for old, new in self.done[body, scope].introduced if old not in names}
        targets = []
        for name in names:
            yield name, scope
            target = self.done[name, scope].value
            assert isinstance(target, nodes.Function)
            targets.append(target)

        # A slot's space can contain free coefficients even if the body never uses the slot.
        spaces = tuple(target.space for target in targets)
        extra = []
        for name, target in zip(names, targets, strict=True):
            if (
                target in occupied
                or occurs(target, spaces)
                or (target is not name and occurs(target, (body, *avoid)))
            ):
                extra.append((name, _rename(node, name, (target, *avoid))))
            occupied.add(target)
        return _Scope(scope.keys, scope.renames + tuple(extra))

    def index_scope(
        self,
        node: nodes.ComponentTensor | nodes.IndexSum,
        scope: _Scope,
        avoid: tuple[Construction, ...],
        surviving: tuple[nodes.Index, ...],
    ) -> Generator[_Request, None, _Scope]:
        """Choose distinct axes before rebuilding a body that depends on their extents."""
        for index in surviving:
            yield index, scope
        occupied = {self.done[i, scope].value for i in surviving}
        extra = []
        existing = dict(scope.renames)
        for index in node.indices:
            yield index, scope
            target = self.done[index, scope].value
            assert isinstance(target, nodes.Index)
            if target in occupied or (target is not index and occurs(target, avoid)):
                target = _rename(node, index, (target, *avoid))
            occupied.add(target)
            if target is not existing.get(index, index):
                extra.append((index, target))
        return _Scope(scope.keys, scope.renames + tuple(extra))

    def rebuild(
        self, node: nodes.Base, outer: _Scope, inner: _Scope
    ) -> Generator[_Request, None, _Result]:
        """Only the body and its declarations see the binder's new scope."""
        selected = self.fields(node)
        changes: dict[Field[Construction], Construction] = {}
        free: set[tuple[nodes.Function, nodes.Function]] = set()
        scoped: set[tuple[nodes.Function, nodes.Function]] = set()
        for field in node.construction_fields:
            scope = inner if field in node.scope else outer
            if field in node.labels:
                renamed = dict(outer.renames).get(node)
                if renamed is not None:
                    changes[field] = renamed.label
                    continue
                # Explicit replacements can change labels. Lexical renames cannot.
                scope = _Scope(outer.keys)
            if field not in selected:
                # A declaration excluded from value substitution still needs its rename.
                if scope.renames == ():
                    continue
                scope = _Scope(frozenset(), scope.renames)
            if len(scope.keys) == 0 and scope.renames == ():
                continue

            value = construction_field(node, field)
            changed = False
            for child in construction_nodes(value):
                yield child, scope
                result = self.done[child, scope]
                if result.value is not child:
                    changed = True
                if len(result.introduced) > 0 and field not in node.labels:
                    occurrences = scoped if field in node.scope else free
                    occurrences.update(result.introduced)
            if changed:
                changes[field] = map_construction(
                    value, lambda child: self.done[child, scope].value
                )

        if len(changes) == 0:
            return _Result(node)

        return _finish(node, changes, free, scoped)


def _finish(
    node: nodes.Base,
    changes: dict[Field[Construction], Construction],
    free: set[tuple[nodes.Function, nodes.Function]],
    scoped: set[tuple[nodes.Function, nodes.Function]],
) -> _Result:
    """Report changed functions that remain free outside this node."""
    if isinstance(node, nodes.Zero):
        (indices,) = node.operand_fields
        if indices in changes:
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
    return _Result(result, frozenset(free))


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
    return substitute(node, mapping, fields=operand_fields)


def _renamed_label(
    node: nodes.Base, name: nodes.Base, avoid: Sequence[Construction]
) -> tuple[Construction, ...]:
    """Record a capture-avoidance identity without referring to its binding node.

    The scoped operands, original name and ordered avoidance context distinguish
    this renaming. Substitution must subsequently treat the label as fixed.
    """
    body = tuple(construction_field(node, field) for field in node.scope)
    return ("uflx.rename", name, body, tuple(avoid))
