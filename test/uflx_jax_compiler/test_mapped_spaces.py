# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Physical fields share the reference space's coefficient layout."""

import basix
import jax
import numpy as np
import pytest

from uflx.arithmetic import conjugate, num
from uflx.calculus import coordinate, curl, directional_derivative, divergence, gradient, integral
from uflx.forms import conjugate_space, form, function, partial, tensor_product, value_space
from uflx.geometry import (
    create_mesh,
    density,
    induced_mesh,
    pull_back,
    push_forward,
    reference_value,
    restrict,
)
from uflx.nodes import MappedSpace
from uflx.passes import lower
from uflx.tensors import tensor
from uflx_basix.cells import cell
from uflx_basix.facets import interface_mesh, interface_values, subentity
from uflx_basix.spaces import function_space
from uflx_extensions.quadrature import apply_quadrature
from uflx_jax_compiler.interpreter import trace

from ..uflx_basix.meshes import single_cell_mesh
from .quadrature import integrate_at


def test_reference_value_of_a_supplied_nedelec_field():
    triangle = basix.CellType.triangle
    mesh = single_cell_mesh(triangle)
    cell = mesh.topology[0]
    V = function_space(mesh, basix.create_element(basix.ElementFamily.N1E, triangle, 1))
    u = function(V, "u")
    reference = form(pull_back(reference_value(u, V), cell), u)
    vertices = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 3.0]])
    point = np.array([0.2, 0.3])

    physical = tensor((num(3.0), num(5.0)))
    applied = partial(reference, physical)
    for expr in (applied, lower(applied)):
        evaluate = trace(expr, mesh.coordinate_function, cell.source)
        np.testing.assert_allclose(evaluate(vertices, point), [6.0, 15.0])


@pytest.mark.parametrize("on_edge", [False, True])
def test_embedded_piola_field_holds_dofs_fixed_under_shape_differentiation(on_edge):
    triangle = basix.CellType.triangle
    T = cell(triangle)
    P1 = basix.create_element(basix.ElementFamily.P, triangle, 1)
    N1E = basix.create_element(basix.ElementFamily.N1E, triangle, 1)
    X = tensor_product(function_space(T, P1), value_space((3,)))
    x, h = function(X, "x"), function(X, "h")
    mesh = create_mesh(x, value_space((3,)))
    U = function_space(T, N1E)
    V = function_space(mesh, N1E)
    u = function(V, "u")
    assert u.domain == mesh and u.value_shape == (3,)
    u_ref = function(U, "u")
    physical = push_forward(u_ref, mesh, U.law)
    if on_edge:
        parent, chart, _ = subentity(mesh, dimension=1, local_entity=0)
        rule = basix.make_quadrature(basix.CellType.interval, 2)
        edge = induced_mesh(parent, chart)
        field = restrict(u, parent, chart)
        energy = integral(field @ field, edge)
        expected_energy = integral(
            (pull_back(pull_back(physical @ physical, parent), chart)) * density(edge[0]),
            chart.source,
        )
    else:
        rule = basix.make_quadrature(triangle, 2)
        energy = integral(u @ u, mesh)
        expected_energy = integral(physical @ physical, mesh)
    oracle = trace(apply_quadrature(lower(expected_energy), *rule), x, u_ref)
    derivative = directional_derivative(energy, x, h)
    actual = trace(apply_quadrature(lower(derivative), *rule), x, h, u)
    vertices = np.array([[1.0, 0.0, 2.0], [2.0, 0.0, 3.0], [0.0, 3.0, 4.0]])
    direction = np.array([[0.2, 0.0, 0.1], [1.0, -0.7, 0.1], [0.8, 0.4, -0.2]])
    dofs = np.array([0.2, 0.7, -1.3])
    _, expected = jax.jvp(lambda coords: oracle(coords, dofs), (vertices,), (direction,))
    np.testing.assert_allclose(actual(vertices, direction, dofs), expected, atol=1e-10)


def test_substituting_a_physical_expression_after_cell_lowering():
    triangle = basix.CellType.triangle
    mesh = single_cell_mesh(triangle)
    RT = basix.create_element(basix.ElementFamily.RT, triangle, 1)
    u = function(function_space(mesh, RT), "u")
    slot = form(lower(pull_back(u, mesh[0])), u)
    action = partial(slot, coordinate(mesh))
    coords = np.array([[0.5, 1.0], [1.0, 4.0], [2.0, 1.0]])
    r, s = 0.2, 0.3
    for expr in (action, lower(action)):
        evaluate = trace(expr, mesh.coordinate_function, mesh[0].source)
        np.testing.assert_allclose(evaluate(coords, [r, s]), [1 - r - s, r, s] @ coords)


@pytest.mark.parametrize("family", [basix.ElementFamily.P, basix.ElementFamily.RT])
@pytest.mark.parametrize("conjugate_reference", [False, True], ids=["map-first", "conjugate-first"])
def test_field_in_conjugate_mapped_space_uses_physical_mapping(family, conjugate_reference):
    K = cell(basix.CellType.triangle)
    P1 = basix.create_element(basix.ElementFamily.P, K.cell_type, 1)
    x = function(tensor_product(function_space(K, P1), value_space((2,))), "x")
    mesh = create_mesh(x, value_space((2,)))
    element = basix.create_element(family, K.cell_type, 1)
    V = function_space(mesh, element, scalar_type="complex")
    u = function(V, "u")
    W = (
        MappedSpace(conjugate_space(V.reference_space), mesh, V.law)
        if conjugate_reference
        else conjugate_space(V)
    )
    w = function(W, "w")
    vertices = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 3.0]])
    point = np.array([0.2, 0.4])
    dofs = np.array([1 + 2j, -2 + 1j, 3 - 4j])

    sample = lower(pull_back(w, mesh[0]))
    ordinary = trace(lower(pull_back(u, mesh[0])), x, u, K)
    expected = ordinary(vertices, dofs, point).conj()
    np.testing.assert_allclose(trace(sample, x, w, K)(vertices, dofs.conj(), point), expected)
    # Substituting a physical field into the lowered representation must also commute.
    supplied = lower(partial(form(sample, w), conjugate(u)))
    np.testing.assert_allclose(trace(supplied, x, u, K)(vertices, dofs, point), expected)


@pytest.mark.parametrize("dimension", [2, 3])
@pytest.mark.parametrize(
    "family, op", [(basix.ElementFamily.RT, divergence), (basix.ElementFamily.N1E, curl)]
)
def test_piola_energy_on_two_independent_triangles(family, op, dimension):
    """Check mass and the commuting derivative against direct reference tabulation."""
    triangle = basix.CellType.triangle
    P1 = basix.create_element(basix.ElementFamily.P, triangle, 1)
    E = basix.create_element(family, triangle, 1)
    X = tensor_product(function_space(cell(triangle), P1), value_space((dimension,)))
    x = function((X, X), "x")
    meshes = tuple(map(create_mesh, x))
    u = function(tuple(function_space(m, E) for m in meshes), "u")

    def energy(w, m):
        a = op(w, m)
        return w @ w + a * a

    a = sum(integral(energy(w, m), m) for w, m in zip(u, meshes, strict=True))
    coordinates = (
        np.array([[0.0, 0.0, 1.0], [2.0, 0.0, 2.0], [1.0, 3.0, 1.0]])[:, :dimension],
        np.array([[1.0, 0.0, 0.0], [2.0, 1.0, 1.0], [0.0, 1.0, 2.0]])[:, :dimension],
    )
    dofs = (np.array([0.3, 0.1, -0.8]), np.array([0.4, 0.7, -0.3]))
    bindings = dict(zip((*x, *u), (*coordinates, *dofs), strict=True))
    actual = integrate_at(a, bindings, degree=2)
    points, weights = basix.make_quadrature(triangle, 2)
    basis = E.tabulate(1, points)
    expected = 0.0
    for vertices, c in zip(coordinates, dofs, strict=True):
        J = (vertices[1:] - vertices[0]).T
        scale = np.sqrt(np.linalg.det(J.T @ J))
        w, dx, dy = np.einsum("dqiv,i->dqv", basis, c)
        if family == basix.ElementFamily.RT:
            physical = w @ J.T / scale
            derivative = (dx[:, 0] + dy[:, 1]) / scale
        else:
            physical = w @ np.linalg.pinv(J)
            derivative = (dx[:, 1] - dy[:, 0]) / scale
        expected += scale * (weights @ ((physical**2).sum(axis=1) + derivative**2))
    np.testing.assert_allclose(actual, expected, rtol=1e-6)


def test_gradient_of_trace_projects_the_parent_gradient():
    K = cell(basix.CellType.triangle)
    X = coordinate(K)
    D = create_mesh(tensor((num(2) * X[0], X[1])))
    parent, chart, _ = subentity(D, dimension=1, local_entity=0)
    E = induced_mesh(parent, chart)
    u = coordinate(D)[0]

    def at_midpoint(field):
        return trace(lower(pull_back(field, E[0])), chart.source)(np.array([0.5]))

    # The edge tangent is (-2, 1). Project (1, 0) onto its span.
    np.testing.assert_allclose(
        at_midpoint(gradient(restrict(u, parent, chart), E)), [0.8, -0.4], rtol=1e-6
    )
    np.testing.assert_allclose(at_midpoint(restrict(gradient(u, D), parent, chart)), [1, 0])


@pytest.mark.parametrize(
    "family", [basix.ElementFamily.P, basix.ElementFamily.RT, basix.ElementFamily.N1E]
)
def test_physical_restriction_lowers_to_the_same_reference_integral(family):
    D = single_cell_mesh(basix.CellType.triangle)
    parent, chart, _ = subentity(D, dimension=1, local_entity=0, permutation=1)
    u = function(function_space(D, basix.create_element(family, basix.CellType.triangle, 1)), "u")
    F = induced_mesh(parent, chart)
    field = restrict(u, parent, chart)
    assert field.domain is F and field.value_shape == u.value_shape
    assert lower(integral(field, F)) is lower(
        integral((pull_back(pull_back(u, parent), chart)) * density(F[0]), chart.source)
    )


def test_gradient_before_and_after_interface_restriction():
    X = coordinate(cell(basix.CellType.triangle))
    a = create_mesh(X)
    b = create_mesh(tensor((num(1) - X[1], X[0] + X[1])))
    interface = (
        subentity(a, dimension=1, local_entity=0),
        subentity(b, dimension=1, local_entity=1),
    )
    w = coordinate(a)[0], coordinate(b)[0]
    full = interface_values(gradient(w), interface)
    tangential = gradient(interface_values(w, interface))
    assert full == interface_values((gradient(w[0], a), gradient(w[1], b)), interface)
    assert tangential == gradient(interface_values(w, interface), interface_mesh(interface))

    def at_midpoint(field):
        expr = lower(pull_back(field, interface_mesh(interface)[0]))
        return trace(expr, interface_mesh(interface).topology)(np.array([0.5]))

    # The shared edge has tangent (-1, 1).
    for g, t in zip(full, tangential, strict=True):
        np.testing.assert_allclose(at_midpoint(g), [1, 0])
        np.testing.assert_allclose(at_midpoint(t), [0.5, -0.5], rtol=1e-6)
