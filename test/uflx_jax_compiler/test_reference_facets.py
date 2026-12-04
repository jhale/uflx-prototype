# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Standard reference facets with fixed or assembler-selected orientation."""

import basix
import jax
import numpy as np
import pytest

import uflx_jax_compiler
from uflx.tensors import gathered_index
from uflx_basix.cells import create_topology
from uflx_basix.facets import reference_facet_normal, subentity
from uflx_extensions.runtime_arrays import runtime_array


@pytest.mark.parametrize(
    ("cell_type", "facet", "code", "order"),
    [
        (basix.CellType.interval, 1, 0, (0,)),
        (basix.CellType.triangle, 2, 1, (1, 0)),
        (basix.CellType.quadrilateral, 3, 1, (1, 0)),
        (basix.CellType.tetrahedron, 2, 2, (2, 0, 1)),
        (basix.CellType.tetrahedron, 1, 3, (1, 0, 2)),
        (basix.CellType.hexahedron, 5, 2, (2, 0, 3, 1)),
        (basix.CellType.prism, 1, 4, (3, 2, 1, 0)),
        (basix.CellType.pyramid, 1, 5, (2, 1, 0)),
    ],
)
def test_reference_facet_maps_vertices_in_ufcx_order(cell_type, facet, code, order):
    parent_cell = create_topology(cell_type)[0]
    selection = subentity(
        parent_cell,
        dimension=parent_cell.reference_cell.dimension - 1,
        local_entity=facet,
        permutation=code,
    )
    inclusion = selection.inclusion
    assert selection.cell is parent_cell
    normal = reference_facet_normal(selection)
    F = inclusion.parameter_domain
    points = basix.cell.geometry(F.cell_type)
    mapped = jax.vmap(uflx_jax_compiler.trace(inclusion.parameterisation, F))(points)
    vertices = basix.cell.topology(cell_type)[-2][facet]
    expected = basix.cell.geometry(cell_type)[vertices]
    np.testing.assert_allclose(mapped, expected[list(order)], atol=1e-7)
    np.testing.assert_allclose(
        uflx_jax_compiler.trace(normal)(), basix.cell.facet_outward_normals(cell_type)[facet]
    )


def test_facet_and_permutation_can_be_supplied_at_runtime():
    triangle = basix.CellType.triangle
    facets = runtime_array("facets", shape=(2,), dtype=np.int32)
    permutations = runtime_array("permutations", shape=(2,), dtype=np.uint8)
    parent_cell = create_topology(triangle)[0]
    with pytest.raises(TypeError, match="integer"):
        subentity(parent_cell, dimension=1, local_entity=facets[1])
    with pytest.raises(TypeError, match="integer"):
        subentity(parent_cell, dimension=1, local_entity=0, permutation=permutations[1])
    selection = subentity(
        parent_cell,
        dimension=1,
        local_entity=gathered_index(facets, (1,)),
        permutation=gathered_index(permutations, (1,)),
    )
    inclusion = selection.inclusion
    normal = reference_facet_normal(selection)
    assert inclusion.free_indices == normal.free_indices == ()
    chart = jax.jit(
        uflx_jax_compiler.trace(
            inclusion.parameterisation, inclusion.parameter_domain, facets, permutations
        )
    )
    outward = jax.jit(uflx_jax_compiler.trace(normal, facets))
    vertices = basix.cell.geometry(triangle)
    for f, edge in enumerate(basix.cell.topology(triangle)[1]):
        a, b = vertices[edge]
        for p in range(2):
            t = 0.75 if p else 0.25
            result = chart(
                np.array([0.25]), np.array([0, f], dtype=np.int32), np.array([0, p], dtype=np.uint8)
            )
            np.testing.assert_allclose(result, (1 - t) * a + t * b)
        np.testing.assert_allclose(
            outward(np.array([0, f], dtype=np.int32)), basix.cell.facet_outward_normals(triangle)[f]
        )

    with pytest.raises(TypeError, match="requires dtype int32"):
        outward(np.array([0.0, 1.0]))
    with pytest.raises(ValueError, match="shape"):
        outward(np.array([1], dtype=np.int32))


def test_one_facet_array_indexes_cells_with_different_numbers_of_facets():
    facets = runtime_array("facets", shape=(2,), dtype=np.int32)
    triangle = basix.CellType.triangle
    quadrilateral = basix.CellType.quadrilateral
    plus_cell, minus_cell = create_topology(triangle, quadrilateral)
    plus = reference_facet_normal(
        subentity(plus_cell, dimension=1, local_entity=gathered_index(facets, (0,)))
    )
    minus = reference_facet_normal(
        subentity(minus_cell, dimension=1, local_entity=gathered_index(facets, (1,)))
    )
    kernel = jax.jit(uflx_jax_compiler.trace(plus - minus, facets))
    plus_normals = basix.cell.facet_outward_normals(triangle)
    minus_normals = basix.cell.facet_outward_normals(quadrilateral)
    for i in range(len(plus_normals)):
        for j in range(len(minus_normals)):
            np.testing.assert_allclose(
                kernel(np.array([i, j], dtype=np.int32)), plus_normals[i] - minus_normals[j]
            )


@pytest.mark.parametrize("dimension", [0, 1])
def test_tetrahedron_subentity_inclusion(dimension):
    tetrahedron = basix.CellType.tetrahedron
    parent_cell = create_topology(tetrahedron)[0]
    entities = basix.cell.topology(tetrahedron)[dimension]
    vertices = basix.cell.geometry(tetrahedron)
    entity_local_index = runtime_array("entity_local_index", (1,), dtype=np.int32)
    permutation = runtime_array("quadrature_permutation", (1,), dtype=np.uint8)
    inclusion = subentity(
        parent_cell,
        dimension=dimension,
        local_entity=gathered_index(entity_local_index, (0,)),
        permutation=gathered_index(permutation, (0,)),
    ).inclusion
    domain = inclusion.parameter_domain
    points = basix.cell.geometry(domain.cell_type)
    runtime = uflx_jax_compiler.trace(
        inclusion.parameterisation, domain, entity_local_index, permutation
    )
    for i, entity in enumerate(entities):
        fixed = subentity(parent_cell, dimension=dimension, local_entity=i).inclusion
        expected = vertices[entity]
        chart = uflx_jax_compiler.trace(fixed.parameterisation, domain)
        np.testing.assert_allclose(jax.vmap(chart)(points), expected)
        for code in range(1 + dimension):
            mapped = jax.vmap(runtime, (0, None, None))(
                points, np.array([i], dtype=np.int32), np.array([code], dtype=np.uint8)
            )
            np.testing.assert_allclose(mapped, expected[::-1] if code else expected)
