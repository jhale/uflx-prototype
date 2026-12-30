# SPDX-License-Identifier: MIT
"""Oriented reference grids for subentity maps and basis tabulation."""

from functools import cache
from operator import index

import basix
import numpy as np

from uflx import nodes

from .cells import BasixCell
from .cells import cell as reference_cell


@cache
def _vertex_orders(cell_type, entity_type, num_vertices):
    """Vertex order for each Basix subentity permutation on this entity type."""
    count = {1: 1, 2: 2, 3: 6, 4: 8}[num_vertices]
    orders = np.tile(np.arange(num_vertices, dtype=np.int32), (count, 1))

    if count > 1:
        p1 = basix.create_element(basix.ElementFamily.P, cell_type, 1)
        for code in range(1, count):
            # Inverse DOF permutation maps oriented quadrature points into the cell.
            p1.permute_subentity_closure_inv(orders[code], code, entity_type)

    orders.setflags(write=False)

    return orders


def selection(
    i: int | nodes.AbstractExpression,
) -> tuple[int | tuple[()], int | nodes.AbstractExpression]:
    """A fixed selector narrows the grid. An empty tuple retains the full axis."""
    if isinstance(i, nodes.AbstractExpression):
        return (), i

    return index(i), 0


def entity_vertices(
    K: BasixCell, dimension: int, local_entity: int | tuple[()], permutation: int | tuple[()]
):
    """Oriented vertices with leading entity and permutation axes."""
    dimension = index(dimension)
    if not 0 <= dimension < K.dimension:
        raise ValueError("expected a proper subentity dimension")

    entities = basix.cell.topology(K.cell_type)[dimension]
    types = basix.cell.subentity_types(K.cell_type)[dimension]
    name = "facet" if dimension == K.dimension - 1 else "entity"

    if isinstance(local_entity, tuple):
        if len(set(types)) != 1:
            raise ValueError(f"a runtime {name} number requires a single reference {name} type")

        entity_type = types[0]
    else:
        if not 0 <= local_entity < len(entities):
            raise IndexError(f"local {name} number is outside the reference cell")

        entity_type = types[local_entity]
        entities = [entities[local_entity]]

    orders = _vertex_orders(K.cell_type, entity_type, len(entities[0]))

    if isinstance(permutation, int):
        if not 0 <= permutation < len(orders):
            raise IndexError(f"quadrature permutation is outside the {name}'s orientation range")

        orders = orders[[permutation]]

    vertices = basix.cell.geometry(K.cell_type)
    points = vertices[np.asarray(entities)[:, orders]]

    return reference_cell(entity_type), points


def facet_points(vertices, points):
    """Apply each affine chart to all quadrature points."""
    origin = vertices[:, :, :1]
    tangents = vertices[:, :, 1 : points.shape[1] + 1] - origin
    return origin + points @ tangents
