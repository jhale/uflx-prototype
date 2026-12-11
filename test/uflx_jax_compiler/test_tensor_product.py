# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

import basix
import numpy as np
import pytest

from uflx.calculus import coordinate, gradient, integral
from uflx.forms import form, function, symmetric, tensor_product
from uflx.geometry import create_mesh, euclidean_space
from uflx_basix.cells import create_topology
from uflx_basix.evaluation import evaluate_reference_field
from uflx_basix.spaces import function_space
from uflx_extensions.runtime_arrays import runtime_array
from uflx_jax_compiler.interpreter import trace

from ..uflx_basix.meshes import single_cell_mesh


def test_repeated_interval_factor_keeps_two_coordinates_and_four_basis_columns():
    interval = basix.CellType.interval
    t = create_topology(interval)
    p1 = basix.create_element(basix.ElementFamily.P, interval, 1)
    v = function_space(t, p1)[0]
    space = tensor_product(v, v)
    u = function(space, "u")
    domain = (v.domain, v.domain)
    assert u.domain == domain
    assert u.value_shape == ()
    point = ([0.25], [0.75])
    np.testing.assert_allclose(trace(coordinate(domain), domain)(point), [0.25, 0.75])
    weights = np.outer([0.75, 0.25], [0.25, 0.75]).ravel()
    assert trace(form(u, (u,)), domain)(point) == pytest.approx(weights)
    assert trace(u, domain, u)(point, np.arange(4)) == pytest.approx(weights @ np.arange(4))
    mass = integral(u, domain)
    assert trace(form(mass, (u,)), mass)(([[0.5, 0.5]], [1.0])) == pytest.approx([0.25] * 4)


def test_product_mesh_uses_each_geometry_and_cell_density():
    interval = basix.CellType.interval
    mesh = single_cell_mesh(interval)
    p1 = basix.create_element(basix.ElementFamily.P, interval, 1)
    v = function_space(mesh, p1)
    domain = (mesh, mesh)
    u = function(tensor_product(v, v), "u")
    point = ([0.25], [0.75])
    coordinates = mesh.coordinate_function
    vertices = [1.0, 3.0]
    locations = (mesh[0], mesh[0])
    np.testing.assert_allclose(
        trace(coordinate(domain), locations, coordinates)(point, vertices), [1.5, 2.5]
    )
    weights = np.outer([0.75, 0.25], [0.25, 0.75]).ravel()
    assert trace(form(u, (u,)), locations, coordinates)(point, vertices) == pytest.approx(weights)
    area = integral(u, domain)
    assert trace(form(area, (u,)), area, coordinates)(
        ([[0.5, 0.5]], [1.0]), vertices
    ) == pytest.approx(np.ones(4))
    derivative = gradient(u, domain)
    # The last basis function is xi * eta on the cell [1, 3] squared.
    value = trace(derivative, locations, coordinates, u)(point, vertices, [0.0, 0.0, 0.0, 1.0])
    assert value == pytest.approx([0.75 / 2.0, 0.25 / 2.0])


def test_repeated_two_cell_mesh_visits_all_ordered_cell_pairs():
    interval = basix.CellType.interval
    t = create_topology(interval, interval)
    p1 = basix.create_element(basix.ElementFamily.P, interval, 1)
    reference = function_space(t, p1, p1)
    line = euclidean_space((1,))
    x = function(tensor_product(reference, line), "x")
    mesh = create_mesh(x, line)
    v = function_space(mesh, p1, p1)
    u = function(tensor_product(v, v), "u")
    measure = integral(u, (mesh, mesh))
    test = form(measure, (u,))
    values = trace(test, measure, x)(([[0.5, 0.5]], [1.0]), [0.0, 1.0, 1.0, 3.0])
    # Each P1 basis integrates to half the length of its own interval.
    expected = np.outer([0.5, 0.5, 1.0, 1.0], [0.5, 0.5, 1.0, 1.0])
    assert values.reshape(4, 4) == pytest.approx(expected)


def test_three_interval_factors():
    interval = basix.CellType.interval
    t = create_topology(interval)
    p1 = basix.create_element(basix.ElementFamily.P, interval, 1)
    v = function_space(t, p1)[0]
    space = tensor_product(v, v, v)
    u = function(space, "u")
    domain = (v.domain,) * 3
    assert space.factors == (v, v, v)
    assert space.domain == domain
    assert tensor_product(tensor_product(v, v), v).domain == ((v.domain, v.domain), v.domain)

    point = (0.25, 0.5, 0.75)
    weights = np.einsum("i,j,k->ijk", *([1 - p, p] for p in point))
    basis = trace(form(u, (u,)), domain)(point)
    assert basis == pytest.approx(weights.ravel())

    coefficients = np.zeros((2, 2, 2))
    coefficients[-1, -1, -1] = 1.0
    assert trace(u, domain, u)(point, coefficients) == pytest.approx(np.prod(point))
    assert trace(gradient(u, domain), domain, u)(point, coefficients) == pytest.approx(
        [point[1] * point[2], point[0] * point[2], point[0] * point[1]]
    )


def test_domain_independent_middle_factor_keeps_value_axis():
    interval = basix.CellType.interval
    p1 = basix.create_element(basix.ElementFamily.P, interval, 1)
    v = function_space(create_topology(interval), p1)[0]
    space = tensor_product(v, euclidean_space((3,)), v)
    assert space.domain == (v.domain, v.domain)
    assert space.value_shape == (3,)
    u = function(space, "u")
    coefficients = np.zeros((2, 3, 2))
    coefficients[1, 2, 1] = 1.0
    value = trace(gradient(u, space.domain), space.domain, u)((0.25, 0.75), coefficients)
    assert value == pytest.approx(np.array([[0.0, 0.0], [0.0, 0.0], [0.75, 0.25]]))


@pytest.mark.parametrize("flat", [False, True])
def test_nested_field_uses_the_same_coefficients_for_point_and_grid(flat):
    interval = basix.CellType.interval
    p1 = basix.create_element(basix.ElementFamily.P, interval, 1)
    v = function_space(create_topology(interval), p1)[0]
    space = tensor_product(tensor_product(v, v), v)
    u = function(space, "u")
    coeffs = np.arange(8.0).reshape(2, 2, 2)
    if flat:
        coeffs = coeffs.ravel()
    c = runtime_array("c", coeffs.shape, dtype=np.float64)
    x, y, z = (np.array([[a]]) for a in (0.25, 0.6, 0.9))
    samples = evaluate_reference_field(space, c, (x, y, z))
    expected = 4 * x.item() + 2 * y.item() + z.item()
    assert trace(samples, c)(coeffs).item() == pytest.approx(expected)
    assert trace(u, space.domain, u)(((x[0], y[0]), z[0]), coeffs) == pytest.approx(expected)


@pytest.mark.parametrize("packed", [False, True])
def test_matrix_component_selection_in_grid_values_and_point_gradients(packed):
    interval = basix.CellType.interval
    p1 = basix.create_element(basix.ElementFamily.P, interval, 1)
    v = function_space(create_topology(interval), p1)[0]
    matrix = euclidean_space((2, 2))
    factor = symmetric(matrix) if packed else matrix
    space = tensor_product(factor, v)
    u = function(space, "u")
    c = np.arange(factor.dimension * 2.0).reshape(factor.dimension, 2) ** 2
    slots = np.array([[0, 1], [1, 2] if packed else [2, 3]])
    z = np.array([[0.2], [0.8]])
    expected = (1 - z[:, None]) * c[slots, 0] + z[:, None] * c[slots, 1]
    samples = evaluate_reference_field(space, c, (z,))
    np.testing.assert_allclose(trace(samples)(), expected)
    np.testing.assert_allclose(trace(u, v.domain, u)(z[0], c), expected[0])
    grad = trace(gradient(u, v.domain), v.domain, u)(z[0], c)
    np.testing.assert_allclose(grad[..., 0], c[slots, 1] - c[slots, 0])
