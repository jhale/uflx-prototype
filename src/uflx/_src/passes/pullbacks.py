# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from ..algorithms.rewriting import complete_indices, zero_like
from ..algorithms.traversal import preorder, value_rewriter
from ..meshes import is_mesh_cell
from ..nodes import (
    Apply,
    CellMap,
    Curl,
    Divergence,
    DomainMap,
    Form,
    Function,
    Gradient,
    PullBack,
    PushForward,
    ReferenceValue,
    SideMap,
    TransformationLaw,
)
from ..nodes.meshes import MappedFunctionSpace
from ..nodes.static import field_terminal
from ..rules.coordinates import mapped_field, transformed
from ..rules.pullback_algebra import composed, pointwise, pullback_remains
from ..rules.restriction import side_cell
from ..typing.nodes import SupportsPullback
from .applications import expand_applications

if TYPE_CHECKING:
    from ..nodes.expressions import AbstractExpression


def _rule(
    pb: Callable[[AbstractExpression, DomainMap | CellMap | SideMap], AbstractExpression],
    f: AbstractExpression,
    m: DomainMap | CellMap | SideMap,
) -> AbstractExpression:
    # The rule table of expand_pull_backs, for PullBack(f, m).
    match f:
        case Form():
            return pointwise(f, m)
        case Apply(form, arguments):
            return expand_applications(Apply(pb(form, m), arguments))
        case _ if isinstance(m, SideMap) and f.domain is not None:
            return PullBack(f, m)
        case _ if f.domain is None:
            return f
        case PullBack(g, SideMap() as sm) if (cell := side_cell(sm, m)) is not None:
            outer, inner = sm.entries[cell]
            return pb(pb(g, outer), inner)
        case PullBack(_, (SideMap() | CellMap())):
            return PullBack(f, m)
        case PullBack(g, DomainMap() as phi) if isinstance(m, (DomainMap, CellMap)):
            return pb(g, composed(phi, m, pb))
        case Gradient(g, _) if is_mesh_cell(m):
            reference = pb(g, m)
            if reference.domain is None:
                # Apply the constant-gradient rule before cell transport introduces K.
                # Cell transport already requires an admissible full-rank Jacobian.
                original = PullBack(f, m)
                return zero_like(original, original.argument_spaces)
            return transformed(
                Gradient(reference, m.reference_cell), TransformationLaw(("covariant",), 0), m
            )
        case Gradient():
            return PullBack(f, m)
        case Function(MappedFunctionSpace()) if is_mesh_cell(m):
            field = mapped_field(f)
            assert field is not None
            return pb(field, m)
        case ReferenceValue(Function() as u, V) if u.space == V:
            return PullBack(f, m)
        case ReferenceValue(g, V) if isinstance(m, CellMap):
            cell = V.domain[m.cell_slot]
            return transformed(pb(g, cell), V.law, cell, inverse_map=True)
        case ReferenceValue():
            return PullBack(f, m)
        case PushForward(g, domain, law) if is_mesh_cell(m) and m.parent == domain:
            reference_cell = CellMap(m.topology, m.cell_slot)
            reference_value = pb(g, reference_cell)
            return transformed(reference_value, law, m)
        case SupportsPullback() if (local := f.expand_pullback(m)) is not None:
            return local
        case _ if field_terminal(f) or isinstance(f, Divergence | Curl | PushForward):
            return PullBack(f, m)
        case _ if f.is_pointwise:
            # PB06. Only these operations preserve pointwise values under pull-back.
            return pointwise(f, m)
        case _:
            raise TypeError(f"no pull-back rule for {type(f).__name__}")


def expand_pull_backs(f: AbstractExpression) -> AbstractExpression:
    def pb(
        operand: AbstractExpression, mapping: DomainMap | CellMap | SideMap
    ) -> AbstractExpression:
        return expand(PullBack(operand, mapping))

    def rule(e: AbstractExpression) -> AbstractExpression:
        match e:
            case PullBack(g, m):
                return _rule(pb, g, m)
            case _:
                return e

    expand = value_rewriter(rule, complete_indices)
    return expand_applications(expand(f))


def pull_backs_expanded(e: AbstractExpression) -> bool:
    return all(pullback_remains(node) for node in preorder(e) if isinstance(node, PullBack))
