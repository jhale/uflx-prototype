# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Reference subentity inclusions and outward facet normals from Basix."""

from operator import index

import basix
import numpy as np

from uflx.calculus import coordinate
from uflx.geometry import domain_map
from uflx.nodes import AbstractExpression, CellMap, DomainMap, GatheredIndex

from ._literals import table
from .cells import BasixCell
from .cells import cell as reference_cell


def _vertex_orders(cell_type, entity_type, num_vertices):
    """Vertex order for each UFCx quadrature permutation on this entity type."""
    count = {1: 1, 2: 2, 3: 6, 4: 8}[num_vertices]
    orders = np.tile(np.arange(num_vertices, dtype=np.int32), (count, 1))
    if count > 1:
        p1 = basix.create_element(basix.ElementFamily.P, cell_type, 1)
        for code in range(1, count):
            # Inverse DOF permutation maps oriented quadrature points into the cell.
            p1.permute_subentity_closure_inv(orders[code], code, entity_type)
    return orders


def subentity(
    cell: CellMap,
    dimension: int,
    local_entity: int | GatheredIndex | AbstractExpression,
    permutation: int | GatheredIndex | AbstractExpression = 0,
) -> tuple[CellMap, DomainMap]:
    """Select an oriented subentity and return its parent cell and reference inclusion.

    The parameter domain is the reference cell of the selected entity in
    Basix local numbering. Dimension 0 selects a vertex and dimension 1
    selects an edge. Permutation 0 uses the canonical vertex order. A runtime entity
    index requires all entities of the chosen dimension to have the same type.
    """
    if not isinstance(cell, CellMap):
        raise TypeError("expected a cell handle")
    K = cell.reference_cell
    if not isinstance(K, BasixCell):
        raise TypeError("expected a cell with Basix reference geometry")
    dimension = index(dimension)
    if not 0 <= dimension < K.dimension:
        raise ValueError("expected a proper subentity dimension")
    entities = basix.cell.topology(K.cell_type)[dimension]
    types = basix.cell.subentity_types(K.cell_type)[dimension]
    name = "facet" if dimension == K.dimension - 1 else "entity"
    if isinstance(local_entity, (AbstractExpression, GatheredIndex)):
        if len(set(types)) != 1:
            raise ValueError(f"a runtime {name} number requires a single reference {name} type")
        entity_type = types[0]
    else:
        local_entity = index(local_entity)
        if not 0 <= local_entity < len(entities):
            raise IndexError(f"local {name} number is outside the reference cell")
        entity_type = types[local_entity]
        entities = [entities[local_entity]]
        local_entity = 0

    F = reference_cell(entity_type)
    orders = _vertex_orders(K.cell_type, entity_type, len(entities[0]))
    if not isinstance(permutation, (AbstractExpression, GatheredIndex)):
        permutation = index(permutation)
        if not 0 <= permutation < len(orders):
            raise IndexError(f"quadrature permutation is outside the {name}'s orientation range")
        orders = orders[[permutation]]
        permutation = 0

    vertices = basix.cell.geometry(K.cell_type)
    points = vertices[np.asarray(entities)[:, orders]]
    # The first vertex is the origin; the next dimension vertices span the chart.
    origins = points[:, :, 0]
    chart = table(origins)[local_entity, permutation]
    for d in range(dimension):
        tangents = points[:, :, d + 1] - origins
        chart = chart + table(tangents)[local_entity, permutation] * coordinate(F)[d]
    return cell, domain_map(F, chart, K)


def reference_facet_normal(K: BasixCell, local_facet: int | GatheredIndex | AbstractExpression):
    """Return the outward unit normal of a facet in the reference cell's coordinates."""
    if K.dimension == 0:
        raise ValueError("a point has no facets")
    normals = basix.cell.facet_outward_normals(K.cell_type)
    if isinstance(local_facet, (AbstractExpression, GatheredIndex)):
        return table(normals)[local_facet]
    local_facet = index(local_facet)
    if not 0 <= local_facet < len(normals):
        raise IndexError("local facet number is outside the reference cell")
    return table(normals[local_facet])
