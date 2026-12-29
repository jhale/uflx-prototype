# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Reference subentity inclusions and outward facet normals from Basix."""

from functools import cache
from operator import index

import basix
import numpy as np
from numpy.typing import NDArray

from uflx import nodes
from uflx._src.extension import as_domain
from uflx.calculus import coordinate
from uflx.forms import form
from uflx.geometry import Interface, Subentity, domain_map
from uflx_extensions.literals import array, table

from ._sampling import _snap, sample_reference
from .cells import BasixCell
from .cells import cell as reference_cell
from .discretisation import discretise
from .tabulation import tabulate_grid


@cache
def _vertex_orders(cell_type, entity_type, num_vertices):
    """Vertex order for each UFCx quadrature permutation on this entity type."""
    count = {1: 1, 2: 2, 3: 6, 4: 8}[num_vertices]
    orders = np.tile(np.arange(num_vertices, dtype=np.int32), (count, 1))

    if count > 1:
        p1 = basix.create_element(basix.ElementFamily.P, cell_type, 1)
        for code in range(1, count):
            # Inverse DOF permutation maps oriented quadrature points into the cell.
            p1.permute_subentity_closure_inv(orders[code], code, entity_type)

    orders.setflags(write=False)

    return orders


def _entity_vertices(K, dimension, local_entity, permutation):
    """Oriented vertices with leading entity and permutation axes."""
    dimension = index(dimension)
    if not 0 <= dimension < K.dimension:
        raise ValueError("expected a proper subentity dimension")

    entities = basix.cell.topology(K.cell_type)[dimension]
    types = basix.cell.subentity_types(K.cell_type)[dimension]
    name = "facet" if dimension == K.dimension - 1 else "entity"

    if isinstance(local_entity, nodes.AbstractExpression):
        if len(set(types)) != 1:
            raise ValueError(f"a runtime {name} number requires a single reference {name} type")

        entity_type = types[0]
        row = local_entity
    else:
        local_entity = index(local_entity)
        if not 0 <= local_entity < len(entities):
            raise IndexError(f"local {name} number is outside the reference cell")

        entity_type = types[local_entity]
        entities = [entities[local_entity]]
        row = 0  # The fixed chart table contains only the selected entity.

    orders = _vertex_orders(K.cell_type, entity_type, len(entities[0]))

    if not isinstance(permutation, nodes.AbstractExpression):
        permutation = index(permutation)
        if not 0 <= permutation < len(orders):
            raise IndexError(f"quadrature permutation is outside the {name}'s orientation range")

        orders = orders[[permutation]]
        permutation = 0

    vertices = basix.cell.geometry(K.cell_type)
    points = vertices[np.asarray(entities)[:, orders]]

    return reference_cell(entity_type), points, row, permutation


def subentity_inclusion(
    K: BasixCell,
    *,
    dimension: int,
    local_entity: int | nodes.AbstractExpression,
    permutation: int | nodes.AbstractExpression = 0,
) -> nodes.DomainMap:
    """Map the oriented reference subentity into K.

    The parameter domain is the reference cell of the selected entity in
    Basix local numbering. Dimension 0 selects a vertex and dimension 1
    selects an edge. Permutation 0 uses the canonical vertex order. Use
    an integer array entry such as ``facets[0]`` for a runtime selector. A runtime
    entity selector requires all entities of the chosen dimension to have the same type.
    """
    F, points, row, permutation = _entity_vertices(K, dimension, local_entity, permutation)

    # The first vertex is the origin; the next dimension vertices span the chart.
    origins = points[:, :, 0]
    chart = table(origins)[row, permutation]

    for d in range(dimension):
        tangents = points[:, :, d + 1] - origins
        chart = chart + table(tangents)[row, permutation] * coordinate(F)[d]

    return domain_map(F, chart, K)


def subentity(
    cell: BasixCell | nodes.Mesh | nodes.CellMap | Subentity | Interface,
    *,
    dimension: int,
    local_entity: int | nodes.AbstractExpression,
    permutation: int | nodes.AbstractExpression = 0,
) -> Subentity:
    """Select a vertex, edge or face. Permutation orders the reference points.

    Pass a reference cell, a single-cell mesh or a physical subentity directly.
    For a multi-cell mesh, select the parent cell first. F.parameterisation gives
    physical coordinates and pull_back(u, F) gives values on F.reference.
    """
    if not isinstance(cell, nodes.CellMap):
        cell = as_domain(cell)
        if len(cell.topology.cell_types) != 1:
            raise ValueError("select a parent cell before taking a subentity")

        cell = cell[0]

    K = cell.source
    if not isinstance(K, BasixCell):
        raise TypeError("subentity requires a Basix reference cell")

    inclusion = subentity_inclusion(
        K, dimension=dimension, local_entity=local_entity, permutation=permutation
    )
    normal = reference_facet_normal(K, local_entity) if dimension == K.dimension - 1 else None

    return Subentity(cell, inclusion, normal)


def reference_facet_normal(
    K: BasixCell, local_facet: int | nodes.AbstractExpression
) -> nodes.AbstractExpression:
    """Return the outward unit normal to a facet of K in Basix local numbering."""
    if K.dimension == 0:
        raise ValueError("a point has no facets")

    return _facet_vector(basix.cell.facet_outward_normals(K.cell_type), local_facet)


def reference_facet_area_vector(
    K: BasixCell, local_facet: int | nodes.AbstractExpression
) -> nodes.AbstractExpression:
    """Outward normal scaled by the density of the reference facet chart."""
    if K.dimension <= 1:
        return reference_facet_normal(K, local_facet)

    tangents = basix.cell.facet_jacobians(K.cell_type)
    metric = tangents.transpose(0, 2, 1) @ tangents
    density = np.sqrt(np.linalg.det(metric))
    normals = basix.cell.facet_outward_normals(K.cell_type)
    return _facet_vector(normals * density[:, None], local_facet)


def _facet_vector(vectors, local_facet):
    if isinstance(local_facet, nodes.AbstractExpression):
        return table(vectors)[local_facet]

    facet = index(local_facet)
    if not 0 <= facet < len(vectors):
        raise IndexError("local facet number is outside the reference cell")

    return table(vectors[facet])


def facet_values(
    expression: nodes.AbstractExpression,
    points: NDArray[np.float64],
    q: nodes.Index,
    *,
    local_facet: int | nodes.AbstractExpression,
    permutation: int | nodes.AbstractExpression = 0,
) -> nodes.AbstractExpression:
    """Evaluate one parent-cell expression at oriented facet points.

    The result depends on the field DOF arrays and has free point index q.
    Use the same q on adjacent cells to combine matching traces.
    """
    K = expression.domain
    if not isinstance(K, BasixCell) or K.dimension == 0:
        raise ValueError("Expected a field on a positive-dimensional Basix cell")

    body = discretise(form(expression)).opened.body
    return sample_facet(body, K, points, q, local_facet=local_facet, permutation=permutation)


def sample_facet(
    body: nodes.AbstractExpression,
    K: BasixCell,
    points: NDArray[np.float64],
    q: nodes.Index,
    *,
    local_facet: int | nodes.AbstractExpression,
    permutation: int | nodes.AbstractExpression = 0,
) -> nodes.AbstractExpression:
    """Read an already discretised expression on an oriented parent facet."""
    if points.ndim != 2 or points.shape[1] != K.dimension - 1 or len(points) == 0:
        raise ValueError("Expected facet points of shape (n, tdim - 1)")

    if np.iscomplexobj(points) or not np.isfinite(points).all():
        raise ValueError("Expected finite real facet points")

    if q in dict(body.free_indices):
        raise ValueError("Facet point index is already free")

    _, vertices, row, orientation = _entity_vertices(K, K.dimension - 1, local_facet, permutation)
    origin = vertices[:, :, :1]
    tangents = vertices[:, :, 1 : K.dimension] - origin
    parent_points = origin + points @ tangents

    def basis(element, order):
        raw = tabulate_grid(element, order, (parent_points,))
        return array(np.moveaxis(_snap(raw), 0, 2))[row, orientation]

    return sample_reference(body, K, q, basis)
