# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, TypeGuard, runtime_checkable

from uflx._src.nodes import (
    AbstractExpression,
    AbstractTopology,
    CellMap,
    Conormal,
    DomainMap,
    Mesh,
    PullBack,
    PushForward,
    SideMap,
    TransformationLaw,
)

from .calculus import coordinate
from .typing import Variance

if TYPE_CHECKING:
    from .nodes.domains import AbstractCoordinateDomain


def cell_map(parent: AbstractTopology | Mesh, cell_slot: int) -> CellMap:
    return CellMap(parent, cell_slot)


def create_mesh(
    coordinate_function: AbstractExpression, ambient_domain: AbstractCoordinateDomain
) -> Mesh:
    return Mesh(coordinate_function, ambient_domain)


def transformation_law(variances: tuple[Variance, ...], weight: int) -> TransformationLaw:
    return TransformationLaw(variances, weight)


def push_forward(expression: AbstractExpression, mesh: Mesh, law: TransformationLaw) -> PushForward:
    """Transport expression values from the mesh topology using the supplied law."""
    if not isinstance(expression, AbstractExpression):
        raise TypeError("push_forward requires an expression")
    return PushForward(expression, mesh, law)


def is_cell(m: DomainMap | CellMap | SideMap) -> TypeGuard[CellMap]:
    """Whether a map selects a cell of a physical mesh."""
    return isinstance(m, CellMap) and isinstance(m.parent, Mesh)


@runtime_checkable
class _CellInclusion(Protocol):
    @property
    def cell(self) -> CellMap: ...

    @property
    def inclusion(self) -> DomainMap: ...


@dataclass(frozen=True, slots=True)
class _CellChart:
    cell: CellMap
    parameterisation: AbstractExpression


def cell_inclusion(cell: CellMap, parameterisation: AbstractExpression) -> _CellChart:
    """Map a side slot into a cell using an expression in parent reference coordinates."""
    if not isinstance(cell, CellMap) or not isinstance(parameterisation, AbstractExpression):
        raise TypeError("cell_inclusion requires a cell handle and a coordinate expression")
    return _CellChart(cell, parameterisation)


_SideEntry = CellMap | _CellChart | _CellInclusion | tuple[CellMap, DomainMap]


def side_map(source: Mesh | AbstractTopology, *entries: _SideEntry) -> SideMap:
    pairs: list[tuple[CellMap, DomainMap]] = []
    for slot, entry in enumerate(entries):
        if isinstance(entry, CellMap):
            K = entry.reference_cell
            pairs.append((entry, DomainMap(K, coordinate(K), K)))
        elif isinstance(entry, _CellChart):
            F = source[slot].reference_cell
            pairs.append(
                (entry.cell, DomainMap(F, entry.parameterisation, entry.cell.reference_cell))
            )
        elif isinstance(entry, tuple):
            pairs.append(entry)
        elif isinstance(entry, _CellInclusion):
            pairs.append((entry.cell, entry.inclusion))
        else:
            raise TypeError(
                "expected a cell handle, cell inclusion, subentity or (cell, inclusion) pair"
            )
    return SideMap(source, tuple(pairs))


def side_domain(source: AbstractTopology, *entries: _SideEntry) -> Mesh:
    """Build the side mesh from inclusions into cells of their common physical parent."""
    side = side_map(source, *entries)
    parent = side.parent
    if not isinstance(parent, Mesh):
        raise ValueError("side-domain cell handles must belong to a physical mesh")
    coordinate_entries = tuple((parent.topology[cell.cell_slot], A) for cell, A in side.entries)
    coordinate_map = SideMap(source, coordinate_entries)
    return create_mesh(
        PullBack(parent.coordinate_function, coordinate_map),
        parent.ambient_domain,
    )


def conormal(side_map: SideMap, *reference_conormals: AbstractExpression) -> Conormal:
    return Conormal(side_map, reference_conormals)
