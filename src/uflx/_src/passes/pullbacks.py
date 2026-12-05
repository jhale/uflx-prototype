# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from typing_extensions import Protocol, runtime_checkable

from ..algorithms.rewriting import complete_indices, rewrite, zero_like
from ..algorithms.traversal import everywhere, memoized
from ..calculus import expand_curl, expand_divergence
from ..meshes import is_mesh_cell
from ..nodes import (
    Apply,
    CellMap,
    Conormal,
    Coordinate,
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
from ..rules.coordinates import mapped_field, piola_law, transformed
from ..rules.pullback_algebra import composed, pointwise, pullback_remains
from ..rules.restriction import pull_back_conormal, side_cell
from .applications import expand_applications

if TYPE_CHECKING:
    from ..nodes.expressions import AbstractExpression


@runtime_checkable
class _CellPullback(Protocol):
    def _pull_back_on_cell(self, cell: CellMap, /) -> AbstractExpression | None:
        """Expand on this cell, or return None to use the usual pull-back rules."""
        ...


def _rule(
    pb: Callable[[AbstractExpression, DomainMap | CellMap | SideMap], AbstractExpression],
    f: AbstractExpression,
    m: DomainMap | CellMap | SideMap,
) -> AbstractExpression:
    # The rule table of expand_pull_backs, for PullBack(f, m).
    match f:
        case Form():
            return pointwise(f, m, pb)
        case Apply(form, arguments):
            return expand_applications(Apply(pb(form, m), arguments))
        case _ if isinstance(m, SideMap) and f.domain is not None:
            return PullBack(f, m)
        case _ if f.domain is None:
            return complete_indices(PullBack(f, m), f)
        case Coordinate() if isinstance(m, (DomainMap, CellMap)):
            return m.parameterisation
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
        case Divergence() | Curl() if (law := piola_law(f)) is not None:
            if not is_mesh_cell(m) or m.parent != f.domain:
                return PullBack(f, m)
            # The Piola identity applies only to a mapped field.
            field = mapped_field(f.expression)
            assert field is not None
            expand = expand_divergence if isinstance(f, Divergence) else expand_curl
            reference_cell = CellMap(m.topology, m.cell_slot)
            reference = pb(field.expression, reference_cell)
            return transformed(expand(reference, m.reference_cell), law, m)
        case Divergence() | Curl():
            return PullBack(f, m)
        case Conormal(sm) if (cell := side_cell(sm, m)) is not None:
            return pull_back_conormal(f, cell, pb)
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
        case _ if (
            isinstance(m, CellMap)
            and isinstance(f, _CellPullback)
            and (local := f._pull_back_on_cell(m)) is not None
        ):
            return complete_indices(PullBack(f, m), local)
        case _ if field_terminal(f) or isinstance(f, PushForward):
            return PullBack(f, m)
        case _ if f.is_pointwise:
            # PB06. Only these operations preserve pointwise values under pull-back.
            return pointwise(f, m, pb)
        case _:
            raise TypeError(f"no pull-back rule for {type(f).__name__}")


def expand_pull_backs(f: AbstractExpression) -> AbstractExpression:
    # Inner pull-backs first, then the rule for the expression of each pull-back.
    pb = memoized(_rule)

    def expand(e: AbstractExpression) -> AbstractExpression:
        match e:
            case PullBack(g, m):
                return pb(g, m)
            case _:
                return e

    return expand_applications(rewrite(f, expand))


def pull_backs_expanded(e: AbstractExpression) -> bool:
    return everywhere(
        e, lambda n: not isinstance(n, PullBack) or pullback_remains(n.expression, n.map)
    )
