# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Deterministic fingerprints modulo the interpreter's lexical alpha equivalence.

UFLx-specific adapter to the reference algorithm port in _alpha_summary.py,
which contains the paper citation and upstream implementation's license notice.

Summary assembly and cache keys are pure; the adapter owns graph caches and
fresh-token allocation. Traversal is iterative to support deep expression DAGs.

Labels retain exact construction identity; parameter signatures are outside their
own binder. Dependency sets share unchanged branches. Context projection still
scans enclosing bindings: no whole-adapter complexity bound is claimed.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import NamedTuple, TypeAlias

from .. import nodes
from ..nodes.base import construction_encoding, construction_field
from ..nodes.structure import construction_nodes
from ..types import Construction
from ._alpha_dependencies import Dependency, contains, singleton, union, without
from ._alpha_summary import Summary, bind, constructor, variable
from .binding import binding_signature
from .occurrence import bound_in


@dataclass(frozen=True, eq=False, slots=True)
class _Identity:
    """An identity key that keeps its tuple alive without a separate retention map."""

    value: tuple[Construction, ...]

    def __hash__(self) -> int:
        return id(self.value)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Identity) and self.value is other.value


class _NodeInfo(NamedTuple):
    signature: tuple[Construction, ...]
    dependencies: Dependency | None


_AlphaEnvironment: TypeAlias = tuple[tuple[nodes.Function | nodes.Index, int], ...]


class _Request(NamedTuple):
    value: Construction
    environment: _AlphaEnvironment
    key: tuple[object, ...]


class _Recipe(NamedTuple):
    tag: object
    children: tuple[_Request, ...]
    tokens: tuple[int, ...] | None
    scoped_count: int


def _key(value: Construction, environment: _AlphaEnvironment) -> tuple[object, ...]:
    """Build a side-effect-free key from an already projected environment."""
    if isinstance(value, nodes.Base):
        return ("node", value, environment)
    if isinstance(value, tuple):
        # Ordinary tuple equality would conflate 1 and 1.0.
        return ("tuple", _Identity(value), environment)
    return ("literal", construction_encoding(value))


def _value_dependencies(
    value: Construction, info: Mapping[nodes.Base, _NodeInfo]
) -> Dependency | None:
    result = None
    for node in construction_nodes(value):
        result = union(result, info[node].dependencies)
    return result


def _node_dependencies(
    node: nodes.Base,
    signature: tuple[Construction, ...],
    names: Mapping[nodes.Function | nodes.Index, int],
    info: Mapping[nodes.Base, _NodeInfo],
) -> Dependency | None:
    """Compute dependencies from assigned name keys and completed child information."""
    deps = _value_dependencies(signature, info)
    if isinstance(node, nodes.Function | nodes.Index):
        deps = union(deps, singleton(names[node]))

    keys = tuple(names[name] for name in node.bound())
    for field in node.construction_fields:
        if field in node.labels:
            continue

        child = _value_dependencies(construction_field(node, field), info)
        deps = union(deps, without(child, keys) if field in node.scope else child)

    return deps


def _assemble(recipe: _Recipe, results: tuple[Summary, ...]) -> Summary:
    """Combine child summaries independently of traversal, caches and name allocation."""
    if recipe.tokens is None:
        return constructor(recipe.tag, results)

    boundary = 1 + recipe.scoped_count
    inside = constructor(("scoped",), results[1:boundary])
    return constructor(recipe.tag, (results[0], bind(recipe.tokens, inside), *results[boundary:]))


class AlphaHasher:
    """Reuse alpha summaries across expressions within one compiler pass.

    The cache holds strong references to graphs. Discard this object or call
    clear() when the pass finishes. Fingerprints are deterministic across processes
    for the same construction data, but are not a versioned persistent-cache format
    or a cryptographic digest. Always confirm matches with alpha_equivalent.

    Each expression is compared in isolation: free identities remain significant.
    This does not identify open bodies under arbitrary enclosing binders.
    """

    def __init__(self) -> None:
        self._info: dict[nodes.Base, _NodeInfo] = {}
        self._names: dict[nodes.Function | nodes.Index, int] = {}
        self._memo: dict[tuple[object, ...], Summary] = {}
        self._tokens = 0

    def clear(self) -> None:
        """Release cached graphs and summaries; the hasher can then be reused."""
        self._info.clear()
        self._names.clear()
        self._memo.clear()
        self._tokens = 0

    def fingerprint(self, expression: nodes.Base) -> int:
        """Return a candidate key invariant under lexical renaming of bound names."""
        return self._summary(expression).fingerprint

    def _prepare(self, root: nodes.Base) -> None:
        pending: list[tuple[nodes.Base, tuple[Construction, ...] | None]] = [(root, None)]

        while len(pending) > 0:
            node, signature = pending.pop()
            if node in self._info:
                continue

            if signature is None:
                fields = tuple(f for f in node.construction_fields if f not in node.labels)
                signature = binding_signature(node)
                pending.append((node, signature))

                children = list(construction_nodes(signature))
                for field in fields:
                    children.extend(construction_nodes(construction_field(node, field)))
                pending.extend((child, None) for child in children if child not in self._info)
                continue

            if isinstance(node, nodes.Function | nodes.Index):
                _ = self._names.setdefault(node, len(self._names))
            self._info[node] = _NodeInfo(
                signature, _node_dependencies(node, signature, self._names, self._info)
            )

    def _request(self, value: Construction, environment: _AlphaEnvironment) -> _Request:
        if isinstance(value, nodes.Base):
            deps = self._info[value].dependencies
            environment = tuple(
                pair for pair in environment if contains(deps, self._names[pair[0]])
            )
        return _Request(value, environment, _key(value, environment))

    def _recipe(
        self, value: nodes.Base | tuple[Construction, ...], env: _AlphaEnvironment
    ) -> _Recipe:
        if isinstance(value, tuple):
            return _Recipe(("tuple",), tuple(self._request(child, env) for child in value), None, 0)

        names = value.bound()
        tokens = tuple(range(self._tokens, self._tokens + len(names)))
        self._tokens += len(names)
        inner = env
        if names != ():
            inherited = tuple(pair for pair in env if not bound_in(pair[0], value))
            inner = inherited + tuple(zip(names, tokens, strict=True))

        signature = self._request(self._info[value].signature, env)
        scoped: list[_Request] = []
        outside: list[_Request] = []
        for field in value.construction_fields:
            child: Construction = construction_field(value, field)
            if field in value.labels:
                child = ("opaque", construction_encoding(child))

            if field in value.scope:
                scoped.append(self._request(child, inner))
            else:
                outside.append(self._request(child, env))

        return _Recipe(
            ("node", value.identifier, value.argument_names, tuple(f.name for f in value.scope)),
            (signature, *scoped, *outside),
            tokens,
            len(scoped),
        )

    def _summary(self, root: nodes.Base) -> Summary:
        self._prepare(root)
        request = self._request(root, ())
        pending: list[tuple[_Request, _Recipe | None]] = [(request, None)]

        while len(pending) > 0:
            current, recipe = pending.pop()
            if current.key in self._memo:
                continue

            value, environment, key = current
            if recipe is not None:
                self._memo[key] = _assemble(
                    recipe, tuple(self._memo[c.key] for c in recipe.children)
                )
                continue

            if isinstance(value, nodes.Function | nodes.Index):
                token = next((token for name, token in environment if name == value), None)
                if token is not None:
                    self._memo[key] = constructor(
                        ("bound-type", value.identifier), (variable(token),)
                    )
                    continue

            if isinstance(value, nodes.Base) or isinstance(value, tuple):
                recipe = self._recipe(value, environment)
                pending.append((current, recipe))
                pending.extend((child, None) for child in reversed(recipe.children))
            else:
                self._memo[key] = constructor(("literal", construction_encoding(value)))

        result = self._memo[request.key]
        if result.variables is not None:
            raise AssertionError("internal binding token escaped the adapter")
        return result


def alpha_hash(expression: nodes.Base) -> int:
    """Hash one expression modulo alpha equivalence using a temporary cache.

    Equal fingerprints are only candidate matches: confirm with alpha_equivalent.
    Use AlphaHasher when processing several expressions with shared subgraphs.
    """
    return AlphaHasher().fingerprint(expression)
