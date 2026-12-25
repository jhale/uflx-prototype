# SPDX-License-Identifier: MIT
"""Check the dense and mixed local tensors exposed to form compilers."""

from functools import Placeholder

import basix
import jax
import numpy as np
import pytest

from uflx.arithmetic import num
from uflx.binding import occurs_in_values
from uflx.calculus import divergence, gradient, integral
from uflx.forms import form, function, partial, tensor_product, value_space
from uflx.geometry import create_mesh
from uflx.optimisation import lower_optimised
from uflx.passes import expand_applications
from uflx_basix.cells import cell, create_topology
from uflx_basix.discretisation import discretise, dofs, tabulate, tabulate_blocks
from uflx_basix.spaces import function_space
from uflx_extensions.literals import array
from uflx_extensions.quadrature import apply_quadrature
from uflx_jax_compiler.interpreter import trace


@pytest.fixture
def interval():
    K = cell(basix.CellType.interval)
    V = function_space(K, basix.create_element(basix.ElementFamily.P, K.cell_type, 1))
    rule = basix.make_quadrature(K.cell_type, 2)
    mass = np.array([[2, 1], [1, 2]]) / 6
    return K, V, rule, mass


def test_mixed_mass_blocks(interval):
    K, V, rule, mass = interval
    v, q, u, p = (function(V, label) for label in "vqup")
    a = form(integral(v * u + num(2) * q * p, K), ((v, q), (u, p)))
    sampled = apply_quadrature(discretise(a), rule)
    blocks, tables = tabulate_blocks(sampled)
    (v0, q0), (u0, p0) = sampled.opened.arguments
    expected = {(v0, u0): mass, (q0, p0): 2 * mass}
    assert blocks.keys() == expected.keys()
    with jax.enable_x64():
        for key, block in blocks.items():
            np.testing.assert_allclose(trace(block, *tables)(*tables.values()), expected[key])


def test_partial_mass_action(interval):
    K, V, rule, mass = interval
    v, u, w = (function(V, label) for label in "vuw")
    a = form(integral(v * u, K), (v, u))
    action = discretise(expand_applications(partial(a, Placeholder, w)))
    assert action is expand_applications(partial(discretise(a), Placeholder, dofs(w)))

    expr, tables = tabulate(apply_quadrature(action, rule))
    kernel = form(expr, (dofs(w), *tables))
    fixed = expand_applications(partial(kernel, Placeholder, *map(array, tables.values())))
    values = np.array([2.0, 5.0])
    with jax.enable_x64():
        np.testing.assert_allclose(trace(fixed)(values), mass @ values)


def test_coefficient_from_cached_opening_stays_free(interval):
    K, V, _, _ = interval
    v, w = (function(V, label) for label in "vw")
    a = form(integral(v * w, K), (v,))
    data = dofs(a.opened.arguments[0])
    discrete = discretise(a, coefficients={w: data})
    assert occurs_in_values(data, discrete)
    assert discrete is expand_applications(
        partial(discretise(form(integral(v * w, K), (v, w))), Placeholder, data)
    )


@pytest.mark.parametrize("degree", [1, 2])
def test_sampled_triangle_mass(degree):
    """Check the coordinate gradient against Basix on affine and curved triangles."""
    triangle = basix.CellType.triangle
    element = basix.create_element(basix.ElementFamily.P, triangle, degree)
    plane = value_space((2,))
    X = function_space(create_topology(triangle), element)
    x = function(tensor_product(X, plane), "x")
    mesh = create_mesh(x)
    V = function_space(mesh, element)
    v, u = function(V, "v"), function(V, "u")
    points, weights = basix.make_quadrature(triangle, 6)
    body = lower_optimised(integral(v * u, mesh))
    sampled = apply_quadrature(form(body, (v, u)), (points, weights))
    block, tables = tabulate(discretise(sampled))

    coords = element.points @ np.array([[1.2, 0.3], [0.2, -1.5]])
    if degree == 2:
        coords[3, 0] += 0.1
    phi, dx, dy = element.tabulate(1, points)[..., 0]
    jacobian = np.stack((dx @ coords, dy @ coords), axis=-1)
    scale = weights * np.abs(np.linalg.det(jacobian))
    expected = phi.T @ (scale[:, None] * phi)
    with jax.enable_x64():
        kernel = trace(block, dofs(x), *tables)
        np.testing.assert_allclose(kernel(coords, *tables.values()), expected, atol=1e-13)


def test_sampled_divergence_block():
    """Discretise an already sampled RT-DG form with a single quadrature point."""
    triangle = basix.CellType.triangle
    p1 = basix.create_element(basix.ElementFamily.P, triangle, 1)
    rt = basix.create_element(basix.ElementFamily.RT, triangle, 1)
    dg = basix.create_element(basix.ElementFamily.P, triangle, 0, discontinuous=True)
    plane = value_space((2,))
    X = function_space(create_topology(triangle), p1)
    x = function(tensor_product(X, plane), "x")
    mesh = create_mesh(x)
    v = function(function_space(mesh, dg), "v")
    u = function(function_space(mesh, rt), "u")
    body = lower_optimised(integral(v * divergence(u, mesh), mesh))
    points, weights = basix.make_quadrature(triangle, 0)
    sampled = apply_quadrature(form(body, (v, u)), (points, weights))
    block, tables = tabulate(discretise(sampled))

    # On a positively oriented cell the Piola determinant cancels the measure.
    _, dx, dy = rt.tabulate(1, points)
    expected = weights[:, None] * (dx[..., 0] + dy[..., 1])
    with jax.enable_x64():
        kernel = trace(block, dofs(x), *tables)
        np.testing.assert_allclose(kernel(2 * p1.points, *tables.values()), expected, atol=1e-13)


@pytest.mark.parametrize(
    ("component", "directions"),
    [((), (0,)), ((), (1, 0)), ((), (1, 1)), ((), (0, 1, 0)), ((1,), (1, 0))],
)
def test_tensor_product_reference_derivatives(component, directions):
    """Check mixed and repeated derivatives on distinct interval grids."""
    K = cell(basix.CellType.quadrilateral)
    args = basix.ElementFamily.P, K.cell_type, 2, basix.LagrangeVariant.equispaced
    ordering = basix.finite_element.tp_dof_ordering(*args)
    element = basix.create_element(*args, dof_ordering=ordering)
    V = function_space(K, element)
    if component:
        V = tensor_product(V, value_space((2,)))
    v = function(V, "v")
    value = v
    for _ in directions:
        value = gradient(value, K)
    rule = tuple(basix.make_quadrature(basix.CellType.interval, d) for d in (3, 5))
    sampled = apply_quadrature(form(integral(value[(*component, *directions)], K), (v,)), rule)
    block, tables = tabulate(discretise(sampled, factorise=True))

    (x, wx), (y, wy) = rule
    points = np.array([(a, b) for a in x[:, 0] for b in y[:, 0]])
    row = basix.index(directions.count(0), directions.count(1))
    expected = np.kron(wx, wy) @ element.tabulate(len(directions), points)[row, :, :, 0]
    if component:
        expected = np.outer(expected, np.eye(2)[component]).ravel()
    with jax.enable_x64():
        actual = trace(block, *tables)(*tables.values())
        np.testing.assert_allclose(np.ravel(actual), expected, atol=1e-13)


def test_shared_component_dofs():
    from .components import symmetric

    triangle = basix.CellType.triangle
    p1 = basix.create_element(basix.ElementFamily.P, triangle, 1)
    X = function_space(create_topology(triangle), p1)
    x = function(tensor_product(X, value_space((2,))), "x")
    mesh = create_mesh(x)
    V = tensor_product(function_space(mesh, p1), value_space((3,)))
    v = function(V, "v")
    A = symmetric(v)
    body = lower_optimised(integral(A[1, 0] + A[0, 1], mesh))
    sampled = apply_quadrature(form(body, (v,)), basix.make_quadrature(triangle, 1))
    block, tables = tabulate(discretise(sampled))
    with jax.enable_x64():
        kernel = trace(block, dofs(x), *tables)
        expected = np.tile([0, 1 / 3, 0], (3, 1))
        np.testing.assert_allclose(kernel(p1.points, *tables.values()), expected, atol=1e-13)
