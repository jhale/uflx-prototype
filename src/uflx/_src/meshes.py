# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from typing import Literal, TypeGuard

from . import nodes, types
from .maps import Subentity


def cell_map(target: nodes.AbstractTopology | nodes.Mesh, cell_slot: int) -> nodes.CellMap:
    return nodes.CellMap(target, cell_slot)


def create_mesh(
    coordinate_function: nodes.AbstractExpression,
    ambient_domain: nodes.CoordinateDomain | None = None,
) -> nodes.Mesh:
    """Infer a Euclidean ambient domain from a fixed-length coordinate vector."""
    if ambient_domain is None:
        shape = coordinate_function.value_shape
        if len(shape) != 1 or not isinstance(shape[0], int):
            raise ValueError("mesh coordinates require a vector of fixed length")
        ambient_domain = nodes.ValueSpace(shape, types.ScalarType.real)
    return nodes.Mesh(coordinate_function, ambient_domain)


def transformation_law(
    variances: tuple[Literal["covariant", "contravariant"], ...], weight: int
) -> nodes.TransformationLaw:
    return nodes.TransformationLaw(variances, weight)


def push_forward(
    expression: nodes.AbstractExpression, mesh: nodes.Mesh, law: nodes.TransformationLaw
) -> nodes.PushForward:
    """Transport a reference field to the physical mesh using the supplied law."""
    if not isinstance(expression, nodes.AbstractExpression):
        raise TypeError("push_forward requires an expression")
    return nodes.PushForward(expression, mesh, law)


def is_mesh_cell(m: nodes.DomainMap | nodes.CellMap | nodes.SideMap) -> TypeGuard[nodes.CellMap]:
    """Whether a map selects a cell of a physical mesh."""
    return isinstance(m, nodes.CellMap) and isinstance(m.target, nodes.Mesh)


def side_map(
    source: nodes.Mesh | nodes.AbstractTopology,
    *entries: tuple[nodes.CellMap, nodes.DomainMap] | Subentity,
) -> nodes.SideMap:
    """Map an existing mesh or topology to the parent selected by the entries."""
    return nodes.SideMap(source, tuple(e.entry if isinstance(e, Subentity) else e for e in entries))


def induced_side(
    source: nodes.AbstractTopology, *entries: tuple[nodes.CellMap, nodes.DomainMap] | Subentity
) -> nodes.SideMap:
    """Return a map whose source mesh inherits its geometry from the selected parent cells."""
    side = side_map(source, *entries)
    parent = side.target
    if not isinstance(parent, nodes.Mesh):
        raise ValueError("induced side cell handles must belong to a physical mesh")
    coordinate_entries = tuple((parent.topology[cell.cell_slot], A) for cell, A in side.entries)
    coordinate_map = nodes.SideMap(source, coordinate_entries)
    mesh = create_mesh(
        nodes.PullBack(parent.coordinate_function, coordinate_map),
        parent.ambient_domain,
    )
    return nodes.SideMap(mesh, side.entries)


def conormal(
    side_map: nodes.SideMap | Subentity, *reference_conormals: nodes.AbstractExpression
) -> nodes.AbstractExpression:
    """Outward unit conormal of a facet, or oriented conormals on a side mesh."""
    if isinstance(side_map, Subentity):
        from .geometry import physical_conormal

        if reference_conormals != ():
            raise TypeError("a subentity already supplies its reference conormal")
        if side_map.reference_conormal is None or not is_mesh_cell(side_map.cell):
            raise ValueError("conormal requires a physical facet")
        return physical_conormal(side_map.cell, side_map.inclusion, side_map.reference_conormal)
    return nodes.Conormal(side_map, reference_conormals)
