# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from math import factorial

import basix
import jax
import numpy as np
import pytest

from uflx._src.passes import integrals
from uflx._src.passes.contracts import in_core_normal_form
from uflx._src.passes.lowering import lower_spatial
from uflx.arithmetic import num
from uflx.calculus import coordinate, gradient, integral
from uflx.forms import apply, form, function, partial
from uflx.geometry import domain_map, euclidean_space, pull_back
from uflx.passes import expand_arithmetic
from uflx.tensors import index, index_sum
from uflx_basix.cells import cell, create_topology
from uflx_basix.interpolation import interpolate
from uflx_basix.spaces import function_space, tensor_product
from uflx_extensions.quadrature import apply_quadrature
from uflx_jax_compiler.interpreter import trace

from ..testutil import table
from ..uflx.inclusions import affine_map, reference_normal
from ..uflx.sides import outward_conormal
from ..uflx.spaces import space as field_space
from ..uflx_basix.cells import reference_simplex
from ..uflx_basix.meshes import (
    mixed,
    quadrilaterals,
    side_data,
    side_map,
    single_cell_mesh,
    square,
)
from .quadrature import integrate_at


def value(e, P=None, X=()):
    points = {P: X} if P is not None else {}
    return np.real(trace(lower_spatial(e), *points)(*points.values()))


def test_quadratic_form_tabulates_the_element_diagonal():
    triangle = basix.CellType.triangle
    topology = create_topology(triangle)
    (K,) = topology.cell_types
    (V,) = function_space(topology, basix.create_element(basix.ElementFamily.P, triangle, 2))
    u, v, w = (function(V, name) for name in "uvw")
    mass = apply_quadrature(integral(v * u, K), *basix.make_quadrature(triangle, 4))
    a = form(mass, (v, u))
    q = form(apply(a, (w, w)), (w,))
    A = trace(a)()
    np.testing.assert_allclose(trace(q)(), np.diag(A))

    coefficients = np.arange(6.0)
    value = trace(apply(q, (u,)), u)(coefficients)
    np.testing.assert_allclose(value, coefficients @ A @ coefficients)


def test_reference_gradient_of_a_supplied_field():
    triangle = basix.CellType.triangle
    topology = create_topology(triangle)
    cell = topology[0]
    K = cell.source
    V = function_space(topology, basix.create_element(basix.ElementFamily.P, triangle, 1))
    u, v = function(V, "u"), function(V, "v")
    derivative = form(gradient(pull_back(u, cell), K), (u,))
    # v(r, s) = 1 + 2r + 4s, so v(1/4, 1/4) = 5/2.
    for operand, expected in ((v, [2, 4]), (v * v, [10, 20])):
        direct = apply(derivative, (operand,))
        substituted = lower_spatial(partial(derivative, {u: operand}))
        for expr in (direct, substituted):
            np.testing.assert_allclose(trace(expr, v, K)([1.0, 3.0, 5.0], [0.25, 0.25]), expected)


def test_blocked_slot_maps_scalar_gradients_before_expanding_components():
    tetrahedron = basix.CellType.tetrahedron
    mesh = single_cell_mesh(tetrahedron)
    element = basix.create_element(basix.ElementFamily.P, tetrahedron, 1)
    u = function(tensor_product(function_space(mesh, element), euclidean_space((3,))), "u")
    cell_map = mesh[0]
    cell = cell_map.source
    expr = lower_spatial(pull_back(gradient(u, mesh), cell_map))
    kernel = jax.jit(trace(form(expr, (u,)), mesh.coordinate_function, cell))
    coordinates = np.array([[0.0, 0.0, 0.0], [1.0, 0.2, 0.0], [0.0, 2.0, 0.1], [0.3, 0.0, 1.0]])
    point = np.full(3, 0.25)

    derivatives = element.tabulate(1, point[None])[1:, 0, :, 0].T
    mapped = derivatives @ np.linalg.inv(coordinates.T @ derivatives)
    expected = np.einsum("ca,nb->ncab", np.eye(3), mapped)
    np.testing.assert_allclose(kernel(coordinates, point), expected.reshape(12, 3, 3), atol=1e-14)


def test_blocked_gradient_contractions():
    mesh = single_cell_mesh(basix.CellType.tetrahedron)
    element = basix.create_element(basix.ElementFamily.P, basix.CellType.tetrahedron, 1)
    space = tensor_product(function_space(mesh, element), euclidean_space((3,)))
    u, v = (function(space, name) for name in ("u", "v"))
    i, j = index("i"), index("j")
    g, h = gradient(u, mesh), gradient(v, mesh)
    # Unequal coefficients distinguish the direct and transposed terms.
    shear = index_sum((g[i, j] + num(2) * g[j, i]) * h[j, i], (i, j))
    trace_product = index_sum(g[i, i], (i,)) * index_sum(h[j, j], (j,))
    cell_map = mesh[0]
    expr = lower_spatial(pull_back(shear + trace_product, cell_map))
    kernel = jax.jit(trace(form(expr, (u, v)), mesh.coordinate_function, cell_map.source))

    x = np.array([[0.0, 0.0, 0.0], [1.0, 0.2, 0.0], [0.0, 2.0, 0.1], [0.3, 0.0, 1.0]])
    point = np.full(3, 0.25)
    derivatives = element.tabulate(1, point[None])[1:, 0, :, 0].T
    mapped = derivatives @ np.linalg.inv(x.T @ derivatives)
    gradients = np.einsum("ca,nb->ncab", np.eye(3), mapped).reshape(12, 3, 3)
    divergence = np.trace(gradients, axis1=1, axis2=2)
    expected = np.einsum("nij,mji->nm", gradients + 2 * gradients.swapaxes(1, 2), gradients)
    np.testing.assert_allclose(
        kernel(x, point), expected + np.outer(divergence, divergence), atol=1e-14
    )


def test_interpolation_uses_the_element_sampling_points():
    mesh = single_cell_mesh(basix.CellType.triangle)
    P1 = basix.create_element(basix.ElementFamily.P, basix.CellType.triangle, 1)
    V = function_space(mesh, P1)
    x = coordinate(mesh)[0]
    interpolant = pull_back(interpolate(x * x, V), mesh[0])
    at = trace(lower_spatial(interpolant), mesh.coordinate_function, mesh[0].source)
    assert at([[0, 0], [2, 0], [0, 1]], (0.25, 0.5)) == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("n", "cell_type"),
    [
        (1, basix.CellType.interval),
        (2, basix.CellType.triangle),
        (3, basix.CellType.tetrahedron),
    ],
)
def test_a_basix_simplex_is_the_unit_simplex(n, cell_type):
    K = cell(cell_type)
    assert (K.dimension, K.num_vertices) == (n, n + 1)
    simplex = reference_simplex(n)
    assert np.allclose(value(K.vertices), value(simplex.vertices))
    for domain in (simplex, K):
        moment = integral(coordinate(domain)[0] ** num(12), domain)
        assert integrate_at(moment, {}, degree=12) == pytest.approx(
            factorial(12) / factorial(12 + n), rel=1e-12
        )


@pytest.mark.parametrize(
    ("n", "cell_type"), [(2, basix.CellType.triangle), (3, basix.CellType.tetrahedron)]
)
def test_the_tabulated_facet_normals_are_the_cofactor_normals(n, cell_type):
    K, F = cell(cell_type), reference_simplex(n - 1)
    V = value(K.vertices)
    for f, facet in enumerate(basix.cell.topology(cell_type)[n - 1]):
        points = table([[float(x) for x in V[v]] for v in facet])
        A = domain_map(F, affine_map(F, points), K)
        m = value(reference_normal(A, points, K), F, np.full(n - 1, 0.2))
        tabulated = basix.cell.facet_outward_normals(cell_type)[f]
        assert np.allclose(m / np.linalg.norm(m), tabulated)


def facet_integrals(K):
    D, E, B, geometry = square(K)
    u = function(field_space("V", D), "u")
    plus, minus, inside = side_map(D, E, "+"), side_map(D, E, "-"), side_map(D, B, "inside")
    x = coordinate(D)
    env = geometry | {u: {0: num(1) + x[0] + num(2) * x[1], 1: num(3) - x[0] * x[1]}}
    forms = [
        integral(pull_back(u, plus) * outward_conormal(plus)[0], E),
        integral(pull_back(u, plus) - pull_back(u, minus), E),
        integral(outward_conormal(inside)[1] * pull_back(coordinate(D)[0], inside), B),
        integral(pull_back(gradient(u, D)[0], inside) * outward_conormal(inside)[0], B),
    ]
    values = []
    for e in forms:
        out = lower_spatial(integrals.expand_integrals(e))
        out = expand_arithmetic(out)
        assert in_core_normal_form(out)
        values.append(integrate_at(out, env, degree=12))
    return np.array(values)


def test_a_mesh_of_basix_triangles_integrates_as_one_of_unit_simplices():
    assert np.allclose(
        facet_integrals(cell(basix.CellType.triangle)), facet_integrals(reference_simplex(2))
    )


def test_library_conormals_are_separate_from_the_inclusion():
    for K in (cell(basix.CellType.triangle), reference_simplex(2)):
        _, E, _, _ = square(K)
        A, m = side_data(E.topology, 0, "+")
        vector = value(m, A.source, (0.5,))
        assert m.value_shape == (2,) and A.target == K
        assert np.all(np.isfinite(vector)) and np.linalg.norm(vector) > 0


def test_a_mesh_of_quadrilaterals_integrates_through_the_passes():
    D, E, B, geometry = quadrilaterals()
    u = function(field_space("V", D), "u")
    plus, minus, inside = side_map(D, E, "+"), side_map(D, E, "-"), side_map(D, B, "inside")
    x = coordinate(D)
    env = geometry | {u: {0: num(1) + x[0] + num(2) * x[1], 1: num(3) - x[0] * x[1]}}
    exact = [
        (integral(num(1), D), 1),
        (integral(outward_conormal(plus)[0], E), 1),
        (integral(outward_conormal(minus)[0], E), -1),
        (integral(outward_conormal(inside)[0] * pull_back(x[0], inside), B), 1),
        (integral(outward_conormal(inside)[1] * pull_back(x[1], inside), B), 1),
        (integral(pull_back(u, plus) - pull_back(u, minus), E), -0.25),
        (integral(pull_back(gradient(u, D)[0], inside) * outward_conormal(inside)[0], B), None),
    ]
    for e, expected in exact:
        out = lower_spatial(integrals.expand_integrals(e))
        out = expand_arithmetic(out)
        assert in_core_normal_form(out)
        after = integrate_at(out, env, degree=12)
        if expected is not None:
            assert np.isclose(after, expected, rtol=1e-6), (after, expected)


def test_a_mesh_of_triangles_and_a_quadrilateral():
    D, E, B, geometry = mixed()
    assert (
        D.topology is not None
        and len(D.topology.cell_types) == 3
        and len(E.topology.cell_types) == 2
    )
    u = function(field_space("V", D), "u")
    plus, minus, inside = side_map(D, E, "+"), side_map(D, E, "-"), side_map(D, B, "inside")
    # A function that differs between the cells, keyed by the local cell slot.
    x = coordinate(D)
    env = geometry | {
        u: {
            0: num(1) + x[0] + num(2) * x[1],
            1: num(2) - x[0],
            2: num(3) - x[0] * x[1],
        }
    }
    exact = [
        (integral(num(1), D), 1),
        (integral(outward_conormal(plus)[0], E), 0),
        (integral(outward_conormal(plus)[1], E), 0.5),
        (integral(outward_conormal(inside)[0] * pull_back(x[0], inside), B), 1),
        (integral(outward_conormal(inside)[1] * pull_back(x[1], inside), B), 1),
        (integral(u * u, D), None),
        (integral(pull_back(u, plus) - pull_back(u, minus), E), None),
        (integral(pull_back(gradient(u, D)[0], inside) * outward_conormal(inside)[0], B), None),
    ]
    for e, expected in exact:
        out = lower_spatial(integrals.expand_integrals(e))
        out = expand_arithmetic(out)
        assert in_core_normal_form(out)
        before, after = integrate_at(e, env, degree=12), integrate_at(out, env, degree=12)
        assert np.isclose(before, after, rtol=1e-6, atol=1e-9), (before, after)
        if expected is not None:
            assert np.isclose(after, expected, rtol=1e-6, atol=1e-9), (after, expected)


def test_custom_element_supplies_its_own_interpolation_functional():
    from ..uflx_basix.test_spaces import interval_element

    mesh = single_cell_mesh(basix.CellType.interval)
    left = function_space(mesh, interval_element(0.25))
    right = function_space(mesh, interval_element(0.75))
    assert left is not right
    x = coordinate(mesh)[0]
    for V, expected in ((left, 1.5), (right, 2.5)):
        interpolant = pull_back(interpolate(x, V), mesh[0])
        at = trace(lower_spatial(interpolant), mesh.coordinate_function, mesh[0].source)
        assert at([[1.0], [3.0]], (0.5,)) == pytest.approx(expected)


def test_each_custom_element_uses_its_own_basis_table():
    from ..uflx_basix.test_spaces import interval_element

    point = np.array([[0.22]])
    for first_dof in (0.22, 0.22 + 1e-12):
        element = interval_element(first_dof, 0.7)
        (V,) = function_space(create_topology(element.cell_type), element)
        u = function(V, "u")
        weights = np.array([0.0, 1.0])
        expected = element.tabulate(0, point)[0, 0, :, 0] @ weights
        actual = trace(u, u, V.domain)(weights, point[0])
        assert actual == pytest.approx(expected, abs=1e-15, rel=0)
