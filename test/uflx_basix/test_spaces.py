# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

import gc

import basix
import numpy as np
import pytest

from uflx import binding, nodes, spaces
from uflx.domains import disjoint_union
from uflx.nodes import IndexSum
from uflx.spaces import euclidean_space, tensor_product_space
from uflx_basix._elements import element_data
from uflx_basix.cells import cell
from uflx_basix.evaluation import evaluate_reference_field
from uflx_basix.spaces import cell_space, elements, function_space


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
    K = cell(element.cell_type)
    V = function_space(K, element)
    assert isinstance(V, nodes.FunctionSpace)
    assert V.domain is K
    assert elements(V)[0] is element
    same_space = function_space(K, create(order))
    assert same_space is V
    for different_element in (
        create([]),
        create(order, dtype=np.float64),
        create(order, basix.LagrangeVariant.equispaced),
    ):
        different_space = function_space(K, different_element)
        assert different_space is not V


def test_printed_name_does_not_prescribe_a_basis():
    K = cell(basix.CellType.triangle)
    p = basix.create_element(basix.ElementFamily.P, K.cell_type, 1)
    domain = disjoint_union(K, K)
    V = function_space(domain, p, p)
    W = spaces.function_space("triangle P1, triangle P1", domain, spaces.euclidean_space())
    assert str(V) == str(W)
    assert V != W
    assert elements(V) == (p, p)
    with pytest.raises(ValueError, match="finite element space"):
        elements(W)


def test_replaced_domain_must_still_match_the_element():
    K = cell(basix.CellType.triangle)
    Q = cell(basix.CellType.quadrilateral)
    p = basix.create_element(basix.ElementFamily.P, K.cell_type, 1)
    V = function_space(K, p)
    with pytest.raises(ValueError, match="cell type"):
        elements(binding.replace(V, {K: Q}))


def test_topology_slots_are_distinct_even_for_repeated_cell_types():
    triangle = basix.CellType.triangle
    assert disjoint_union(cell(triangle)) is cell(triangle)
    T = disjoint_union(cell(triangle), cell(triangle))
    assert disjoint_union(cell(triangle), cell(triangle)) is T
    assert T.cell_types == (cell(triangle), cell(triangle))
    assert T[0] is not T[1]
    with pytest.raises(ValueError, match="at least one cell"):
        disjoint_union()
    with pytest.raises(ValueError, match="same dimension"):
        disjoint_union(cell(triangle), cell(basix.CellType.interval))


def test_native_elements_follow_topology_slots():
    tri = basix.create_element(basix.ElementFamily.P, basix.CellType.triangle, 1)
    args = basix.ElementFamily.P, basix.CellType.quadrilateral, 2, basix.LagrangeVariant.equispaced
    ordering = basix.finite_element.tp_dof_ordering(*args)
    assert ordering is not None
    quad = basix.create_element(*args, dof_ordering=ordering)
    T = disjoint_union(cell(tri.cell_type), cell(quad.cell_type))
    V = function_space(T, tri, quad)
    assert elements(V) == (tri, quad)
    assert elements(V)[1].dof_ordering == quad.dof_ordering
    assert elements(cell_space(V, 1)) == (quad,)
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


def test_cell_space_selects_a_reference_space_with_local_dofs():
    interval = basix.CellType.interval
    T = disjoint_union(cell(interval), cell(interval))
    p1, p2 = (basix.create_element(basix.ElementFamily.P, interval, degree) for degree in (1, 2))
    V = function_space(T, p1, p2, scalar_type="complex")

    for slot, element in enumerate((p1, p2)):
        local = cell_space(V, slot)
        expected = function_space(cell(interval), element, scalar_type="complex")
        assert local is expected
        assert elements(local) == (element,)

    with pytest.raises(ValueError, match="per cell slot"):
        function_space(T, p1)
    with pytest.raises(ValueError, match="per cell slot"):
        function_space(T, p1, p1, p1)
    with pytest.raises(ValueError, match="slot"):
        cell_space(V, 2)
    with pytest.raises(ValueError, match="slot"):
        cell_space(V, -1)
    assert cell_space(cell_space(V, 0), 0) is cell_space(V, 0)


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
        V = function_space(cell(element.cell_type), element)
        data = element_data(elements(V)[0])
        return type(data), data.construction_arguments

    cls, args = construction()
    # Collect the discarded form and its cached openings before testing reconstruction.
    gc.collect()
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
    v = function_space(cell(interval), p1)
    space = tensor_product_space(v, v)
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


def test_reference_field_coefficient_axes_for_flat_and_nested_value_factors():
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
    E = euclidean_space(2)
    points = (np.array([[0.3]]), np.array([[0.2], [0.7]]))
    flat = np.arange(24, dtype=float)
    for space, shape in (
        (tensor_product_space(U, V, E), (3, 4, 2)),
        (tensor_product_space(U, tensor_product_space(V, E)), (3, 4, 2)),
    ):
        shaped = evaluate_reference_field(space, flat.reshape(shape), points)
        assert shaped.value_shape == (1, 2, 2)
        assert evaluate_reference_field(space, flat, points) is shaped
