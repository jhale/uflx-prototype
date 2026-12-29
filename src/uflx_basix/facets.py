# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Reference subentity inclusions and outward facet normals from Basix."""

from operator import index

import basix
import numpy as np
from numpy.typing import NDArray

from uflx import nodes
from uflx.calculus import coordinate
from uflx.forms import form
from uflx.geometry import conormal, domain_map, induced_chart, restrict
from uflx_extensions.literals import array, table

from ._entities import entity_vertices, facet_points, selection
from ._sampling import _snap, sample_reference
from ._sampling import facet_trace as facet_trace
from .cells import BasixCell
from .tabulation import tabulate_grid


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
    entity, row = selection(local_entity)
    order, permutation = selection(permutation)
    F, points = entity_vertices(K, dimension, entity, order)

    # The first vertex is the origin; the next dimension vertices span the chart.
    origins = points[:, :, 0]
    chart = table(origins)[row, permutation]

    for d in range(dimension):
        tangents = points[:, :, d + 1] - origins
        chart = chart + table(tangents)[row, permutation] * coordinate(F)[d]

    return domain_map(F, chart, K)


# Oriented cell selections are unpacked into the two maps and, on facets, a normal.
_Selection = tuple[nodes.DomainMap, nodes.DomainMap, nodes.AbstractExpression | None]


def subentity(
    cell: BasixCell | nodes.DomainMap,
    *,
    dimension: int,
    local_entity: int | nodes.AbstractExpression,
    permutation: int | nodes.AbstractExpression = 0,
) -> _Selection:
    """Return the parent cell, reference inclusion and optional outward normal.

    For a multi-cell mesh, select a cell first. Use induced_chart(cell, inclusion)
    for integration, nested selections and intrinsic fields.
    """
    if not (isinstance(cell, nodes.DomainMap) and cell.is_cell):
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

    return cell, inclusion, normal


def interface_chart(sides: tuple[_Selection, ...]) -> nodes.DomainMap:
    """Choose the first of a nonempty sequence of aligned physical charts."""
    if sides == ():
        raise ValueError("Expected at least one side")

    for side in sides:
        if not isinstance(side, tuple) or len(side) != 3:
            raise TypeError("Expected an oriented cell selection")

    cell, inclusion, _ = sides[0]
    common = induced_chart(cell, inclusion)
    for parent, chart, _ in sides[1:]:
        if (
            chart.source != common.topology
            or not isinstance(parent.target, nodes.DomainMap)
            or parent.target.ambient_domain != common.ambient_domain
        ):
            raise ValueError("Interface sides must share reference and ambient domains")

    return common


def interface_values(
    expression: nodes.AbstractExpression | tuple[nodes.AbstractExpression, ...],
    sides: tuple[_Selection, ...],
) -> tuple[nodes.PullBack, ...]:
    """Restrict a common expression or one expression per incident cell."""
    common = interface_chart(sides)
    fields = expression if isinstance(expression, tuple) else (expression,) * len(sides)
    return tuple(
        restrict(field, cell, inclusion, chart=common)
        for field, (cell, inclusion, _) in zip(fields, sides, strict=True)
    )


def interface_normals(sides: tuple[_Selection, ...]) -> tuple[nodes.PullBack, ...]:
    """Read all outward conormals on the same physical chart."""
    common = interface_chart(sides)
    return tuple(conormal(cell, chart, m, chart=common) for cell, chart, m in sides)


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

    from .discretisation import discretise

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

    entity, row = selection(local_facet)
    order, orientation = selection(permutation)
    _, vertices = entity_vertices(K, K.dimension - 1, entity, order)
    parent_points = facet_points(vertices, points)

    def basis(element, order, offset):
        raw = tabulate_grid(element, order, (parent_points,), offset)
        return array(np.moveaxis(_snap(raw), 0, 2))[row, orientation]

    return sample_reference(body, K, q, basis)
