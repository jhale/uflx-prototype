# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from . import nodes, types


def cell_map(target: nodes.AbstractTopology | nodes.Mesh, cell_slot: int) -> nodes.DomainMap:
    return nodes.DomainMap(cell_source(target, cell_slot), cell_slot, target)


def cell_source(
    target: nodes.AbstractTopology | nodes.Mesh, slot: int
) -> nodes.AbstractReferenceCell:
    if type(slot) is not int:
        raise TypeError("cell slot must be an integer")

    cells = target.topology.cell_types
    if not 0 <= slot < len(cells):
        raise ValueError("invalid cell slot")

    cell = cells[slot]
    if not isinstance(cell, nodes.AbstractReferenceCell):
        raise ValueError("cell must be a reference cell")

    return cell


def domain_map(
    source: nodes.CoordinateDomain | nodes.AbstractTopology | tuple[types.SpatialDomain, ...],
    parameterisation: nodes.AbstractExpression,
    target: types.Argument[nodes.CoordinateDomain],
) -> nodes.DomainMap:
    return nodes.DomainMap(source, parameterisation, target)


def pull_back(expression: nodes.AbstractExpression, map: nodes.DomainMap) -> nodes.PullBack:
    """Read a field on the source of a map."""
    return nodes.PullBack(expression, map, ((), 0), False)


def induced_mesh(cell: nodes.DomainMap, inclusion: nodes.DomainMap) -> nodes.Mesh:
    """Compose the cell coordinates with a proper reference inclusion."""
    from .meshes import create_mesh

    if inclusion.target != cell.source:
        raise ValueError("inclusion must target the parent reference cell")

    if not isinstance(inclusion.source, nodes.AbstractReferenceCell):
        raise TypeError("expected a reference cell as the source of the inclusion")

    if inclusion.source.dimension >= cell.cell.dimension:
        raise ValueError("expected a proper subentity")

    if not isinstance(cell.target, nodes.Mesh):
        raise TypeError("geometry requires a physical parent")

    return create_mesh(pull_back(cell.parameterisation, inclusion), cell.target.ambient_domain)


def physical_components(
    value: nodes.AbstractExpression,
    cell: nodes.DomainMap,
    inclusion: nodes.DomainMap,
    mesh: nodes.Mesh | None,
) -> nodes.PullBack:
    """Use the first chart's mesh for aligned restrictions from different parents."""
    from .meshes import push_forward, transformation_law

    source = induced_mesh(cell, inclusion)
    if mesh is None:
        mesh = source
    elif source.topology != mesh.topology or source.ambient_domain != mesh.ambient_domain:
        raise ValueError("interface sides must share reference and ambient domains")

    return push_forward(value, mesh, transformation_law((), 0))


def restrict(
    expression: nodes.AbstractExpression,
    cell: nodes.DomainMap,
    inclusion: nodes.DomainMap,
    *,
    mesh: nodes.Mesh | None = None,
) -> nodes.PullBack:
    """Read physical components on the induced mesh or an aligned interface mesh."""
    value = pull_back(pull_back(expression, cell), inclusion)
    return physical_components(value, cell, inclusion, mesh)


def on_reference_cell(
    field: nodes.AbstractExpression, cell: nodes.DomainMap
) -> nodes.AbstractExpression:
    """Select a topology slot or identify a product with its reference cell."""
    from .calculus import coordinate

    assert isinstance(cell.target, nodes.Mesh)
    K = cell.cell
    if field.domain is K and not (
        isinstance(field, nodes.PullBack) and isinstance(field.map, nodes.Mesh)
    ):
        return field

    if K.factors != () and field.domain == K.factors:
        return pull_back(field, domain_map(K, coordinate(K), K.factors))

    return pull_back(field, cell.target.topology[cell.cell_slot])
