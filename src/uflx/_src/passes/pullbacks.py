# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from collections.abc import Callable

from .. import nodes, types
from ..algorithms.rewriting import value_rewriter
from ..algorithms.traversal import canonical_values, contains_operation
from ..maps import pull_back
from ..nodes.maps import Coordinates
from ..rules.applications import expand_application
from ..rules.coordinates import field_resolver
from ..rules.pullbacks import expand_pullback, pullback_remains


def expand_pull_backs(f: nodes.AbstractExpression) -> nodes.AbstractExpression:
    return expand_selected_pull_backs(f, lambda m: True)


def expand_selected_pull_backs(
    f: nodes.AbstractExpression,
    select: Callable[[nodes.AbstractExpression | nodes.Inclusion | nodes.InverseMap], bool],
) -> nodes.AbstractExpression:
    """Expand reads along the selected maps, including those exposed by composition."""

    return _expand(f, select, None)


def resolve_reads(
    f: nodes.AbstractExpression,
    resolve: Callable[[nodes.AbstractExpression, nodes.Inclusion], nodes.AbstractExpression | None],
) -> nodes.AbstractExpression:
    """Resolve selected physical reads while retaining curl and divergence for Piola rules."""
    return _expand(f, lambda m: True, resolve)


def substitute_fields(
    f: nodes.AbstractExpression,
    fields: dict[nodes.Variable, tuple[nodes.Variable, types.TransformationLaw]],
) -> nodes.AbstractExpression:
    """Select reference fields on each physical cell before expanding their derivatives."""
    return resolve_reads(f, field_resolver(fields))


def _expand(
    f: nodes.AbstractExpression,
    select: Callable[[nodes.AbstractExpression | nodes.Inclusion | nodes.InverseMap], bool],
    resolve: Callable[[nodes.AbstractExpression, nodes.Inclusion], nodes.AbstractExpression | None]
    | None,
) -> nodes.AbstractExpression:
    def rule(node: nodes.AbstractExpression) -> nodes.AbstractExpression:
        if not isinstance(node, nodes.PullBack):
            return expand_application(node)

        mapping = node.mapping
        if isinstance(mapping, nodes.InverseMap) or not select(node.map):
            return node

        if (
            resolve is not None
            and isinstance(mapping, nodes.Inclusion)
            and isinstance(mapping.target, nodes.Domain)
        ):
            replacement = resolve(node.expression, mapping)
            if replacement is not None:
                return replacement

            if isinstance(node.expression, nodes.Divergence | nodes.Curl):
                return node

        # Value traversal visits the field. A substitution can also carry
        # nested reads in its coordinates, especially after composition.
        if isinstance(mapping, Coordinates):
            x = expand(mapping.expression)
            if x != mapping.expression:
                return pull_back(node.expression, x, source=mapping.source, target=mapping.target)

        return expand_pullback(node, expand)

    if not contains_operation(f, nodes.PullBack, nodes.Application):
        return f

    expand = value_rewriter(rule)
    return expand(f)


def pull_backs_expanded(e: nodes.AbstractExpression) -> bool:
    return all(
        pullback_remains(node) for node in canonical_values(e) if isinstance(node, nodes.PullBack)
    )
