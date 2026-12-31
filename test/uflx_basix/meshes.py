# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Small meshes and named side selections shared by the numerical tests."""

import basix
import numpy as np

import uflx.geometry as geometry
from uflx.calculus import coordinate
from uflx.forms import function, tensor_product, value_space
from uflx.geometry import parametrised_domain
from uflx_basix.cells import BasixCell, cell
from uflx_basix.spaces import function_space
from uflx_extensions.literals import table

from ..uflx.sides import side
from ..uflx.spaces import space as field_space
from .cells import reference_simplex


def single_cell_mesh(cell_type):
    T = cell(cell_type)
    P1 = basix.create_element(basix.ElementFamily.P, cell_type, 1)
    x = function(tensor_product(function_space(T, P1), value_space((T.dimension,))), "x")
    return parametrised_domain(x)


def vertex_mesh(T, cells, vertices, *, label="x"):
    """Build a first-order coordinate coefficient and its cell-local bindings."""
    vertices = np.asarray(vertices, dtype=float)
    shape = (vertices.shape[1],)
    if isinstance(T.cell_types[0], BasixCell):
        elements = tuple(
            basix.create_element(basix.ElementFamily.P, K.cell_type, 1) for K in T.cell_types
        )
        X = function_space(T, *elements)
        x = function(tensor_product(X, value_space(shape)), label)
        values = np.empty((X.num_dofs, *shape))
        for j, row in enumerate(cells):
            for vertex, (dof,) in zip(row, X.elements[j].entity_dofs[0], strict=True):
                values[X.cell_dofs[j][dof]] = vertices[vertex]
        values = values.ravel()
        bindings = {f"coefficients:{label}": values}
    else:
        # ReferenceSimplex fixtures supply an affine field on each reference cell.
        x = function(field_space("geometry", T, shape, scalar_type="real"), label)

        def coordinates(cell, row):
            origin = vertices[row[0]]
            edges = vertices[list(row[1:])] - origin
            return table(origin) + table(edges.T) @ coordinate(cell)

        bindings = {
            x: {
                j: coordinates(cell, row)
                for j, (cell, row) in enumerate(zip(T.cell_types, cells, strict=True))
            }
        }
    return parametrised_domain(x), bindings


def push_forward(f, domain, law=None):
    """Use the toy function space's law when an example omits it."""
    return geometry.push_forward(f, domain, f.space.law if law is None else law)


def restrictions(domain, sides, selection):
    """Bind a fixture's explicit facet selections to their parent domain."""
    entries = sides[selection]
    if any(parent.target != geometry.reference_topology(domain) for parent, _, _ in entries):
        raise ValueError("fixture side has a different parent")
    return tuple((domain[parent.slot], inclusion, normal) for parent, inclusion, normal in entries)


def diagonal(T, I):
    """The diagonal of a square with triangles (0, 1, 2) and (0, 2, 3)."""
    return {"+": side(T, I, (0, (0, 2))), "-": side(T, I, (1, (0, 1)))}


def boundary(T, I):
    """The four exterior edges of the same pair of triangles."""
    return {"inside": side(T, I, (0, (0, 1)), (0, (1, 2)), (1, (1, 2)), (1, (0, 2)))}


def square(K):
    I = (
        cell(basix.CellType.interval)
        if K == cell(basix.CellType.triangle)
        else reference_simplex(1)
    )
    T = geometry.disjoint_union(K, K)
    D, bindings = vertex_mesh(T, ((0, 1, 2), (0, 2, 3)), [(0, 0), (1, 0), (1, 1), (0, 1)])
    return D, diagonal(T, I), boundary(T, I), bindings
