# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Cell-local interpolation with physical components and non-identity geometry."""

import basix
import jax
import numpy as np
import pytest

from uflx.algorithms import bottom_up
from uflx.arithmetic import logarithm, num
from uflx.calculus import coordinate, directional_derivative, gradient, integral
from uflx.forms import function, symmetric
from uflx.geometry import euclidean_space, pull_back, push_forward
from uflx.nodes import EuclideanSpace, Integral, Mesh
from uflx.passes import lower
from uflx.tensors import tensor
from uflx_basix.cells import create_topology
from uflx_basix.interpolation import Interpolate, _interpolate_cell, interpolate
from uflx_basix.spaces import function_space, tensor_product
from uflx_extensions.quadrature import apply_quadrature
from uflx_jax_compiler.interpreter import trace
from uflx_jax_compiler.interpreter import trace as jax_trace


@pytest.fixture
def curved_triangle():
    T = create_topology(basix.CellType.triangle)
    (K,) = T.cell_types
    P2 = basix.create_element(basix.ElementFamily.P, K.cell_type, 2)
    x = function(tensor_product(function_space(T, P2), euclidean_space((2,))), "x")
    mesh = Mesh(x, EuclideanSpace((2,), "real"))
    r, s = P2.points.T
    coords = np.column_stack((0.25 * r + s, 2 * r + s + 0.3 * r * s))

    def geometry(points):
        jacobians = np.array([[[0.25, 1], [2 + 0.3 * s, 1 + 0.3 * r]] for r, s in points])
        return jacobians, np.linalg.det(jacobians), np.linalg.inv(jacobians)

    return T, mesh, P2, x, coords, geometry


@pytest.mark.parametrize(
    "target_family,source_symmetry",
    [
        (basix.ElementFamily.N1E, False),
        (basix.ElementFamily.RT, False),
        (basix.ElementFamily.Regge, False),
        (basix.ElementFamily.Regge, True),
        (basix.ElementFamily.HHJ, False),
    ],
)
def test_curved_reversed_triangle_matches_basix(curved_triangle, target_family, source_symmetry):
    T, mesh, P2, x, coords, geometry = curved_triangle
    (K,) = T.cell_types
    E = basix.create_element(target_family, K.cell_type, 1)
    V = function_space(T, E)
    factor = euclidean_space(V.value_shape)
    U = tensor_product(function_space(T, P2), symmetric(factor) if source_symmetry else factor)
    u = function(U, "u")
    physical_source = push_forward(u, mesh, U.law)
    coeffs = np.random.default_rng(52).normal(size=(P2.dim, U.block_size))
    point = np.array([[0.23, 0.37]])

    physical = P2.tabulate(0, E.points)[0, :, :, 0] @ coeffs
    if source_symmetry:
        physical = physical[:, [0, 1, 1, 2]]
    samples = E.pull_back(physical[:, None, :], *geometry(E.points))[:, 0, :]
    dofs = E.interpolation_matrix @ samples.T.ravel()
    reference = dofs @ E.tabulate(0, point)[0, 0]
    physical_interpolant = interpolate(physical_source, function_space(mesh, E))
    local = lower(pull_back(physical_interpolant.expression, T[0]))
    actual_ref = trace(local, x, u, K)(coords, coeffs.ravel(), point[0])
    np.testing.assert_allclose(actual_ref, reference.reshape(V.value_shape), atol=1e-11)
    expected = E.push_forward(reference[None, None, :], *geometry(point)).reshape(V.value_shape)
    assert physical_interpolant.domain is mesh
    value = lower(pull_back(physical_interpolant, mesh[0]))
    actual = jax.jit(trace(value, x, u, K))(coords, coeffs.ravel(), point[0])
    np.testing.assert_allclose(actual, expected, atol=1e-11)


def test_regge_to_symmetric_lagrange(curved_triangle):
    T, mesh, P2, x, coords, geometry = curved_triangle
    (K,) = T.cell_types
    regge = basix.create_element(basix.ElementFamily.Regge, K.cell_type, 1)
    u = function(function_space(mesh, regge), "u")
    interpolant = interpolate(
        u, tensor_product(function_space(mesh, P2), symmetric(euclidean_space((2, 2))))
    )
    local = lower(pull_back(interpolant, mesh[0]))

    coeffs = np.random.default_rng(17).normal(size=regge.dim)
    basis = regge.tabulate(0, P2.points)[0]
    reference = np.einsum("qav,a->qv", basis, coeffs)
    physical = regge.push_forward(reference[:, None, :], *geometry(P2.points))[:, 0]
    point = np.array([[0.23, 0.37]])
    expected = P2.tabulate(0, point)[0, 0, :, 0] @ physical
    actual = jax.jit(trace(local, x, u, K))(coords, coeffs, point[0])
    np.testing.assert_allclose(actual, expected.reshape(2, 2), atol=1e-11)


def test_symmetric_regge_transfer_on_embedded_triangle():
    T = create_topology(basix.CellType.triangle)
    (K,) = T.cell_types
    p1 = basix.create_element(basix.ElementFamily.P, K.cell_type, 1)
    regge = basix.create_element(basix.ElementFamily.Regge, K.cell_type, 1)
    x = function(tensor_product(function_space(T, p1), euclidean_space((3,))), "x")
    mesh = Mesh(x, EuclideanSpace((3,), "real"))
    V = tensor_product(function_space(mesh, p1), symmetric(euclidean_space((3, 3))))
    W = function_space(mesh, regge)
    stress = function(V, "stress")

    coordinates = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 1.0], [0.0, 1.0, 1.0]])
    jacobian = (coordinates[1:] - coordinates[0]).T
    tangent = jacobian @ np.linalg.pinv(jacobian)
    matrix = np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 5.0], [3.0, 5.0, 6.0]])
    packed = np.tile(matrix[np.tril_indices(3)], (p1.dim, 1))

    on_regge = interpolate(stress, W)
    for expr in (on_regge, interpolate(on_regge, V)):
        local = lower(pull_back(expr, mesh[0]))
        actual = trace(local, x, stress, K)(coordinates, packed, [0.2, 0.3])
        np.testing.assert_allclose(actual, tangent @ matrix @ tangent, atol=1e-11)


def test_reference_nedelec_function_uses_its_source_law():
    T = create_topology(basix.CellType.triangle)
    (K,) = T.cell_types
    P1 = basix.create_element(basix.ElementFamily.P, K.cell_type, 1)
    N1E = basix.create_element(basix.ElementFamily.N1E, K.cell_type, 1)
    x = function(tensor_product(function_space(T, P1), euclidean_space((3,))), "x")
    mesh = Mesh(x, EuclideanSpace((3,), "real"))
    U = function_space(T, N1E)
    u = function(U, "u")
    physical_u = push_forward(u, mesh, U.law)
    mapped = tensor_product(function_space(mesh, P1), euclidean_space((3,)))
    for source in (u, pull_back(physical_u, mesh[0])):
        with pytest.raises(ValueError, match="input domain"):
            interpolate(source, mapped)
    # P1 reproduces the affine Nedelec field on this planar triangle.
    expressions = (interpolate(physical_u, mapped), physical_u)
    coordinates = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 1]])
    coeffs, point = np.arange(N1E.dim, dtype=float), np.array([0.25, 0.5])
    values = [
        jax_trace(lower(pull_back(expr, mesh[0])), x, u, K)(coordinates, coeffs, point)
        for expr in expressions
    ]
    np.testing.assert_allclose(*values)


def test_ambient_field_on_two_mesh_cells_uses_each_targets_points_and_basis():
    T = create_topology(basix.CellType.interval, basix.CellType.interval)
    K = T.cell_types[0]
    P1, P2 = (basix.create_element(basix.ElementFamily.P, K.cell_type, p) for p in (1, 2))
    x = function(tensor_product(function_space(T, P1, P1), euclidean_space((1,))), "x")
    mesh = Mesh(x, EuclideanSpace((1,), "real"))
    X = coordinate(mesh.ambient_domain)[0]
    mapped = function_space(mesh, P1, P2)
    with pytest.raises(ValueError, match="per cell slot"):
        function_space(mesh, P1)
    physical = interpolate(X * X, mapped)
    assert isinstance(physical.expression, Interpolate)
    field = coordinate(mesh)[0] ** num(2)
    mesh_field = interpolate(field, mapped)

    coords = np.array([[0.0], [2.0], [2.0], [3.0]])
    for slot, expected in enumerate((2.0, 2.5**2)):
        cell = mesh[slot]
        for local in (pull_back(mesh_field, cell), pull_back(physical, cell)):
            assert local.domain is K
            np.testing.assert_allclose(jax_trace(lower(local), x, K)(coords, [0.5]), expected)
        slope = lower(pull_back(gradient(physical, mesh), cell))
        value = jax_trace(slope, x, K)(coords, [0.25])
        np.testing.assert_allclose(value, [2.0 if slot == 0 else 4.5])

    rule = basix.make_quadrature(K.cell_type, 4)

    def quadrature(node):
        if isinstance(node, Integral) and node.integration_domain == K:
            return apply_quadrature(node, *rule)
        return node

    discrete = bottom_up(lower(integral(physical, mesh)), quadrature)
    value = jax_trace(discrete, x)(coords)
    np.testing.assert_allclose(value, 31 / 3)


def test_reference_rotation_on_the_second_triangle():
    T = create_topology(basix.CellType.triangle, basix.CellType.triangle)
    cell_type = basix.CellType.triangle
    P1 = basix.create_element(basix.ElementFamily.P, cell_type, 1)
    P2 = basix.create_element(basix.ElementFamily.P, cell_type, 2)
    N1E = basix.create_element(basix.ElementFamily.N1E, cell_type, 1)
    x = function(tensor_product(function_space(T, P1, P1), euclidean_space((2,))), "x")
    mesh = Mesh(x, EuclideanSpace((2,), "real"))
    cell = mesh[1]
    theta = function(tensor_product(function_space(T, P2, P2), euclidean_space((2,)))[1], "theta")
    V = function_space(T, N1E, N1E)
    result = _interpolate_cell(theta, V[1], cell)
    assert result.domain is cell.reference_cell

    # Only the second cell has valid geometry. Supply just its six rotation DOFs per component.
    coords = np.array([[np.nan, np.nan]] * 3 + [[0, 0], [2, 0], [2, 1]])
    r, s = P2.points.T
    X = 2 * (r + s)
    nodal_values = np.column_stack((X**2 - s, X))
    value = jax.jit(trace(lower(result), x, theta, cell.reference_cell))
    np.testing.assert_allclose(value(coords, nodal_values, [0.25, 0.5]), [1.0, 2.5])


def test_interpolation_only_samples_the_selected_cell():
    T = create_topology(basix.CellType.interval, basix.CellType.interval)
    K = T.cell_types[0]
    P1 = basix.create_element(basix.ElementFamily.P, K.cell_type, 1)
    x = function(tensor_product(function_space(T, P1, P1), euclidean_space((1,))), "x")
    mesh = Mesh(x, EuclideanSpace((1,), "real"))
    V = function_space(mesh, P1, P1)
    X = coordinate(mesh.ambient_domain)[0]
    coords = np.array([[1.0], [2.0], [-2.0], [-1.0]])

    # Each expression has finite samples only on its own cell.
    for cell, f in zip(mesh, (logarithm(X), logarithm(-X)), strict=True):
        restriction = pull_back(interpolate(f, V), cell)
        assert restriction.domain is K
        midpoint = jax.jit(trace(lower(restriction), x, K))(coords, np.array([0.5]))
        np.testing.assert_allclose(midpoint, np.log(2) / 2)


def test_mapped_interpolation_field_and_shape_derivatives():
    kind = basix.CellType.triangle
    T = create_topology(kind)
    P1 = basix.create_element(basix.ElementFamily.P, kind, 1)
    P2 = basix.create_element(basix.ElementFamily.P, kind, 2)
    N1E = basix.create_element(basix.ElementFamily.N1E, kind, 1)
    X = tensor_product(function_space(T, P1), euclidean_space((2,)))
    x, dx = function(X, "x"), function(X, "dx")
    mesh = Mesh(x, EuclideanSpace((2,), "real"))
    U = tensor_product(function_space(mesh, P2), euclidean_space((2,)))
    theta, dtheta = function(U, "theta"), function(U, "dtheta")
    value = interpolate(theta, function_space(mesh, N1E))
    energy = integral(value @ value, mesh)
    rule = basix.make_quadrature(kind, 2)

    def quadrature(node):
        if isinstance(node, Integral) and node.integration_domain == T.cell_types[0]:
            return apply_quadrature(node, *rule)
        return node

    def trace(expression, *inputs):
        discrete = bottom_up(lower(expression), quadrature)
        return jax.jit(jax_trace(discrete, *inputs))

    coords = np.array([[0.1, 0.3], [2.0, 0.1], [1.4, 1.1]])
    coeffs = np.arange(2 * P2.dim, dtype=float).reshape(-1, 2) / 5
    kernel = trace(energy, x, theta)
    for variable, direction, tangents, data in (
        (theta, dtheta, (np.zeros_like(coords), np.sin(coeffs)), np.sin(coeffs)),
        (x, dx, (np.cos(coords), np.zeros_like(coeffs)), np.cos(coords)),
    ):
        derivative = trace(directional_derivative(energy, variable, direction), x, theta, direction)
        expected = jax.jvp(kernel, (coords, coeffs), tangents)[1]
        np.testing.assert_allclose(derivative(coords, coeffs, data), expected, atol=1e-12)


def test_constant_ambient_vector_interpolated_into_surface_nedelec():
    T = create_topology(basix.CellType.triangle)
    (K,) = T.cell_types
    P1 = basix.create_element(basix.ElementFamily.P, K.cell_type, 1)
    N1E = basix.create_element(basix.ElementFamily.N1E, K.cell_type, 1)
    x = function(tensor_product(function_space(T, P1), euclidean_space((3,))), "x")
    mesh = Mesh(x, EuclideanSpace((3,), "real"))
    f = tensor((num(1), num(2), num(4)))
    result = interpolate(f, function_space(mesh, N1E))
    assert result.domain is mesh and result.value_shape == (3,)

    # The tangent plane is spanned by (1, 0, 0) and (0, 1, 1).
    coords = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 1.0]])
    value = lower(pull_back(result, mesh[0]))
    np.testing.assert_allclose(jax_trace(value, x, K)(coords, [0.2, 0.3]), [1, 3, 3], atol=1e-12)


def test_blocked_density_dofs_on_a_curved_interval():
    T = create_topology(basix.CellType.interval)
    (K,) = T.cell_types
    P1 = basix.create_element(basix.ElementFamily.P, K.cell_type, 1, discontinuous=True)
    E = basix.create_custom_element(
        K.cell_type,
        [],
        P1.wcoeffs,
        P1.x,
        P1.M,
        0,
        basix.MapType.L2Piola,
        P1.sobolev_space,
        True,
        1,
        1,
        P1.polyset_type,
    )
    P2 = basix.create_element(basix.ElementFamily.P, K.cell_type, 2)
    x = function(tensor_product(function_space(T, P2), euclidean_space((1,))), "x")
    mesh = Mesh(x, EuclideanSpace((1,), "real"))
    X = coordinate(mesh)[0]
    field = tensor((X, X * X))
    V = tensor_product(function_space(mesh, E), euclidean_space((2,)))
    result = lower(pull_back(interpolate(field, V), mesh[0]))

    # F(r) = 2 - r - r². The density DOFs use F'(0) = -1 and F'(1) = -3.
    r = P2.points
    coordinates = 2 - r - r**2
    t = 0.25
    expected = (1 - t) * np.array([2.0, 4.0]) / (1 + 2 * t)
    np.testing.assert_allclose(trace(result, x, K)(coordinates, [t]), expected)


def test_symmetric_interpolation_uses_lower_triangle():
    T = create_topology(basix.CellType.triangle)
    (K,) = T.cell_types
    p1 = basix.create_element(basix.ElementFamily.P, K.cell_type, 1)
    x = function(tensor_product(function_space(T, p1), euclidean_space((2,))), "x")
    mesh = Mesh(x, EuclideanSpace((2,), "real"))
    V = tensor_product(function_space(mesh, p1), symmetric(euclidean_space((2, 2))))
    r, s = coordinate(mesh.ambient_domain)[0], coordinate(mesh.ambient_domain)[1]
    field = tensor((tensor((r, num(99))), tensor((r + s, s))))
    interpolant = lower(pull_back(interpolate(field, V), mesh[0]))
    result = trace(interpolant, x, K)(p1.points, [0.2, 0.3])
    np.testing.assert_allclose(result, [[0.2, 0.5], [0.5, 0.3]])
