# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Substitution into mapped spaces must commute with lowering on embedded cells."""

import basix
import numpy as np
import pytest

from uflx.arithmetic import conditional, imaginary_part, less_than, num, real_part
from uflx.calculus import coordinate, directional_derivative, divergence, gradient
from uflx.forms import form, function, partial, tensor_product, value_space
from uflx.geometry import create_mesh, pull_back, push_forward
from uflx.optimisation import lower_optimised
from uflx.passes import expand_applications, lower
from uflx.tensors import component_tensor, index, index_sum, tensor
from uflx_basix.cells import create_topology
from uflx_basix.spaces import function_space
from uflx_extensions.literals import table
from uflx_jax_compiler.interpreter import trace

triangle = basix.CellType.triangle
P2 = basix.create_element(basix.ElementFamily.P, triangle, 2)
R3 = value_space((3,))
X = tensor_product(function_space(create_topology(triangle), P2), R3)
x = function(X, "x")
M = create_mesh(x)
P = gradient(coordinate(M), M)
z = tensor((num(0.0), num(0.0), num(1.0)))


def field(family):
    element = basix.create_element(family, triangle, 1)
    return function(function_space(M, element), family.name)


@pytest.mark.parametrize("family", [basix.ElementFamily.RT, basix.ElementFamily.N1E])
def test_ambient_input_rejected_at_each_binding(family):
    u = field(family)
    a = form(pull_back(u, M[0]), (u,))
    for f in (a, lower(a)):
        with pytest.raises(ValueError, match="tangency"):
            partial(f, z)
        with pytest.raises(ValueError, match="tangency"):
            expand_applications(partial(f, z))
    with pytest.raises(ValueError, match="tangency"):
        directional_derivative(u, u, z, u)
    with pytest.raises(ValueError, match="tangency"):
        directional_derivative(u, u, u, z)
    expand_applications(partial(a, P @ z))
    directional_derivative(u, u, P @ z, u)
    directional_derivative(u, u, u, P @ z)


def test_tangency_follows_the_free_index():
    u, v = field(basix.ElementFamily.RT), field(basix.ElementFamily.N1E)
    a = form(u, (u,))
    i = index("i")
    for value in (u + v, (u @ v) * u, gradient(u @ u, M), gradient(u, M)[0]):
        partial(a, value)
        partial(a, lower(value))
    # Scaling by a different factor per component can leave the tangent plane.
    for body in (u[i] * v[i], u[i] * u[i], u[i] / v[i], u[i] + index_sum(v[i], (i,))):
        with pytest.raises(ValueError, match="tangency"):
            partial(a, component_tensor(body, (i,)))
    ref = function(v.space.reference_space, "ref")
    partial(a, push_forward(ref, M, v.space.law))
    # An ambient vector space on the same surface has no tangency constraint.
    w = function(tensor_product(function_space(M, P2), R3), "w")
    partial(form(w, (w,)), z)
    with pytest.raises(ValueError, match="tangency"):
        partial(a, w)


def test_tangency_requires_one_predicate_for_all_components():
    u, v = field(basix.ElementFamily.RT), field(basix.ElementFamily.N1E)
    a = form(u, (u,))
    i = index("i")
    predicate = less_than(u @ v, num(0))
    partial(a, conditional(predicate, u, v))
    partial(a, component_tensor(conditional(predicate, u[i], v[i]), (i,)))
    with pytest.raises(ValueError, match="tangency"):
        partial(a, conditional(predicate, u, z))
    mixed = conditional(less_than(u[i], num(0)), u[i], v[i])
    with pytest.raises(ValueError, match="tangency"):
        partial(a, component_tensor(mixed, (i,)))


def test_complex_components_preserve_tangency():
    u = field(basix.ElementFamily.RT)
    a = form(u, (u,))
    scale = num(1 + 1j)
    for part in (real_part, imaginary_part):
        partial(a, part(scale * u))
        with pytest.raises(ValueError, match="tangency"):
            partial(a, part(scale * z))


@pytest.mark.parametrize("recipe", [lower, lower_optimised])
def test_projection_and_divergence_on_a_paraboloid(recipe):
    r, s = P2.points.T
    coordinates = np.column_stack((r, s, r**2 + s**2))
    point = np.array([0.2, 0.3])
    J = np.vstack((np.eye(2), 2 * point))
    projector = J @ np.linalg.pinv(J)
    cell = M[0]

    def check(u, expression, value, expected):
        a = form(pull_back(expression, cell), (u,))
        for f in (a, recipe(a)):
            result = recipe(partial(f, value))
            actual = trace(result, x, cell.source)(coordinates, point)
            np.testing.assert_allclose(actual, expected, atol=1e-12)

    for family in (basix.ElementFamily.RT, basix.ElementFamily.N1E):
        u = field(family)
        check(u, u, P @ z, projector[:, 2])
        check(u, u, P @ (P @ z), projector[:, 2])

    # Surface divergence of the projected vertical vector is the surface Laplacian of height.
    u = field(basix.ElementFamily.RT)
    t = point @ point
    check(u, divergence(u, M), P @ z, 4 * (1 + 2 * t) / (1 + 4 * t) ** 2)

    matrix = np.arange(9.0).reshape(3, 3)
    A = table(matrix)
    for family in (basix.ElementFamily.HHJ, basix.ElementFamily.Regge):
        sigma = field(family)
        for value in (P @ A, A @ P, gradient(u, M)):
            with pytest.raises(ValueError, match="tangency"):
                partial(form(sigma, (sigma,)), value)
        check(sigma, sigma, P @ A @ P, projector @ matrix @ projector)
