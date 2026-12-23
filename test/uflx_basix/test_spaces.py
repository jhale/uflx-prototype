# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

import basix
import numpy as np
import pytest

from uflx.geometry import euclidean_space
from uflx.nodes import IndexSum
from uflx_basix.basis import BasixBasis
from uflx_basix.cells import cell, create_topology
from uflx_basix.evaluation import evaluate_reference_field
from uflx_basix.spaces import function_space, tensor_product


def test_native_variant_precision_and_dof_order_are_part_of_the_space():
    def create(order, variant=basix.LagrangeVariant.gll_warped, dtype=np.float32):
        return basix.create_element(
            basix.ElementFamily.P,
            basix.CellType.interval,
            3,
            variant,
            dof_ordering=order,
            dtype=dtype,
        )

    order = [1, 0, 3, 2]
    element = create(order)
    T = create_topology(element.cell_type)
    (K,) = T.cell_types
    (V,) = function_space(T, element)
    assert V.domain is K
    assert V.element(0) is element
    (same_space,) = function_space(T, create(order))
    assert same_space is V
    for different_element in (
        create([]),
        create(order, dtype=np.float64),
        create(order, basix.LagrangeVariant.equispaced),
    ):
        (different_space,) = function_space(T, different_element)
        assert different_space is not V


def test_topology_slots_are_distinct_even_for_repeated_cell_types():
    triangle = basix.CellType.triangle
    T = create_topology(triangle, triangle)
    assert create_topology(triangle, triangle) is T
    assert T.cell_types == (cell(triangle), cell(triangle))
    assert T[0] is not T[1]
    with pytest.raises(ValueError, match="at least one cell"):
        create_topology()
    with pytest.raises(ValueError, match="same dimension"):
        create_topology(triangle, basix.CellType.interval)


def test_native_elements_follow_topology_slots():
    tri = basix.create_element(basix.ElementFamily.P, basix.CellType.triangle, 1)
    args = basix.ElementFamily.P, basix.CellType.quadrilateral, 2, basix.LagrangeVariant.equispaced
    ordering = basix.finite_element.tp_dof_ordering(*args)
    assert ordering is not None
    quad = basix.create_element(*args, dof_ordering=ordering)
    T = create_topology(tri.cell_type, quad.cell_type)
    V = function_space(T, tri, quad)
    assert V.elements == (tri, quad)
    assert V.element(1).dof_ordering == quad.dof_ordering
    assert V.cell_dofs == (range(tri.dim), range(tri.dim, tri.dim + quad.dim))
    with pytest.raises(ValueError, match="cell type"):
        function_space(T, quad, tri)
    with pytest.raises(ValueError, match="per cell slot"):
        function_space(T, tri)
    with pytest.raises(ValueError, match="common value shape and map type"):
        function_space(
            T,
            basix.create_element(basix.ElementFamily.RT, tri.cell_type, 1),
            quad,
        )


def test_indexing_a_topology_space_selects_a_reference_space_with_local_dofs():
    interval = basix.CellType.interval
    T = create_topology(interval, interval)
    p1, p2 = (basix.create_element(basix.ElementFamily.P, interval, degree) for degree in (1, 2))
    V = tensor_product(function_space(T, p1, p2, scalar_type="complex"), euclidean_space((2,)))
    V_0, V_1 = V

    for slot, (local, element) in enumerate(zip((V_0, V_1), (p1, p2), strict=True)):
        expected = tensor_product(
            function_space(cell(interval), element, scalar_type="complex"), euclidean_space((2,))
        )
        assert local is V[slot] is expected
        assert local.cell_dofs == (range(2 * element.dim),)

    with pytest.raises(ValueError, match="too many values to unpack"):
        (_,) = V
    with pytest.raises(ValueError, match="per cell slot"):
        function_space(T, p1)
    with pytest.raises(ValueError, match="per cell slot"):
        function_space(T, p1, p1, p1)
    with pytest.raises(IndexError, match="slot"):
        V[2]
    with pytest.raises(IndexError, match="slot"):
        V[-1]
    with pytest.raises(TypeError, match="space on a topology"):
        V[0][0]


@pytest.mark.parametrize(
    "slot, error, message",
    [
        (-1, ValueError, "basis slot is outside the space"),
        (1, ValueError, "basis slot is outside the space"),
        (True, TypeError, "cell slot must be an integer"),
    ],
)
def test_basis_rejects_invalid_slots_at_construction(slot, error, message):
    interval = basix.CellType.interval
    element = basix.create_element(basix.ElementFamily.P, interval, 1)
    V = function_space(create_topology(interval), element)
    with pytest.raises(error, match=message):
        BasixBasis(V, slot)


def interval_element(*points):
    """A custom discontinuous element with DOFs at the given reference points."""
    base = basix.create_element(
        basix.ElementFamily.P, basix.CellType.interval, len(points) - 1, discontinuous=True
    )
    x = base.x
    x[1][0] = np.array(points).reshape(-1, 1)
    return basix.create_custom_element(
        base.cell_type,
        base.value_shape,
        base.wcoeffs,
        x,
        base.M,
        base.interpolation_nderivs,
        base.map_type,
        base.sobolev_space,
        base.discontinuous,
        base.embedded_subdegree,
        base.embedded_superdegree,
        base.polyset_type,
    )


@pytest.mark.parametrize("custom", [False, True])
def test_element_can_be_rebuilt_from_graph_data(custom):
    if custom:
        element = interval_element(0.375)
    else:
        element = basix.create_element(
            basix.ElementFamily.P, basix.CellType.interval, 1, dof_ordering=[1, 0], dtype=np.float32
        )

    def construction():
        (V,) = function_space(create_topology(element.cell_type), element)
        data = V.element_data[0]
        return type(data), data.construction_arguments

    cls, args = construction()
    rebuilt = cls(*args).native
    assert rebuilt is not element
    assert rebuilt.dtype == element.dtype and rebuilt.dof_ordering == element.dof_ordering
    np.testing.assert_array_equal(rebuilt.points, element.points)
    np.testing.assert_array_equal(rebuilt.interpolation_matrix, element.interpolation_matrix)
    np.testing.assert_allclose(
        rebuilt.tabulate(1, element.points), element.tabulate(1, element.points)
    )


def test_reference_field_contracts_one_spatial_factor_per_stage():
    interval = basix.CellType.interval
    p1 = basix.create_element(basix.ElementFamily.P, interval, 1)
    v = function_space(create_topology(interval), p1)
    space = tensor_product(v, v)
    points = (np.array([[0.2], [0.8]]), np.array([[0.1], [0.4], [0.9]]))
    values = evaluate_reference_field(space, np.ones((2, 2)), points)
    outer = values.opened.body
    assert isinstance(outer, IndexSum)
    children = (outer.opened.body.first, outer.opened.body.second)
    (inner,) = (child for child in children if isinstance(child, IndexSum))
    (outer_dof,) = outer.opened.indices
    (inner_dof,) = inner.opened.indices
    assert outer_dof != inner_dof
    point_axes = set(values.opened.indices)
    assert set(dict(outer.free_indices)) == point_axes
    inner_axes = set(dict(inner.free_indices))
    assert outer_dof in inner_axes
    assert len(inner_axes) == 2 and len(inner_axes & point_axes) == 1

    with pytest.raises(ValueError, match="expected coefficient shape"):
        evaluate_reference_field(space, np.ones((5,)), points)
    with pytest.raises(ValueError, match="expected 2 factor point sets"):
        evaluate_reference_field(space, np.ones((2, 2)), points[:1])


def test_reference_field_coefficient_axes_for_explicit_and_blocked_value_factors():
    interval = basix.CellType.interval
    U, V = (
        function_space(
            cell(interval, label=label),
            basix.create_element(
                basix.ElementFamily.P, interval, degree, basix.LagrangeVariant.equispaced
            ),
        )
        for label, degree in (("x", 2), ("y", 3))
    )
    E = euclidean_space((2,))
    points = (np.array([[0.3]]), np.array([[0.2], [0.7]]))
    flat = np.arange(24, dtype=float)
    for space, shape in (
        (tensor_product(U, V, E), (3, 4, 2)),
        (tensor_product(U, tensor_product(V, E)), (3, 8)),
    ):
        shaped = evaluate_reference_field(space, flat.reshape(shape), points)
        assert shaped.value_shape == (1, 2, 2)
        assert evaluate_reference_field(space, flat, points) is shaped
