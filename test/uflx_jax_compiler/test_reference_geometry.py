# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

"""Check reference-cell geometry against direct Basix tabulation."""

import basix
import numpy as np
import pytest

from uflx.calculus import directional_derivative
from uflx.forms import form, function, tensor_product, value_space
from uflx.optimisation import lower_optimised
from uflx_basix.cells import cell
from uflx_basix.discretisation import discretise, tabulate, tabulate_blocks
from uflx_basix.spaces import function_space
from uflx_extensions.quadrature import apply_quadrature
from uflx_extensions.reference_geometry import div_flux, flux, grad, integrate
from uflx_jax_compiler.interpreter import trace

from ..testutil import assert_reference_only


@pytest.mark.parametrize("ambient", [2, 3])
def test_curved_cell(ambient):
    triangle = basix.CellType.triangle
    K = cell(triangle)
    P2 = basix.create_element(basix.ElementFamily.P, triangle, 2)
    RT = basix.create_element(basix.ElementFamily.RT, triangle, 2)
    DG = basix.create_element(basix.ElementFamily.P, triangle, 1, discontinuous=True)
    points, weights = basix.make_quadrature(triangle, degree=8)

    x = function(tensor_product(function_space(K, P2), value_space((ambient,))), "x")
    V = function_space(K, RT)
    Q = function_space(K, DG)
    tau, v = function(V, "tau"), function(Q, "v")
    sigma, u = function(V, "sigma"), function(Q, "u")

    def matrix(f, test, trial):
        body = integrate(f, x)
        a = form(body, test, trial)
        local = discretise(a)
        rule = points, weights
        direct, tables = tabulate_blocks(local, rule=rule)
        assert_reference_only(a, local, *direct.values())
        symbolic, expected = tabulate_blocks(apply_quadrature(local, rule))

        # Opening the sampled form gives fresh slot names, in the same block order.
        assert list(direct.values()) == list(symbolic.values())
        assert tables.keys() == expected.keys()

        for key in tables:
            np.testing.assert_array_equal(tables[key], expected[key])

        body = lower_optimised(body)
        return trace(form(apply_quadrature(body, points, weights), test, trial), x)

    mixed = matrix(
        flux(tau, x) @ flux(sigma, x) + div_flux(tau, x) * u + v * div_flux(sigma, x),
        (tau, v),
        (sigma, u),
    )
    poisson = matrix(grad(v, x) @ grad(u, x), v, u)

    s, t = P2.points.T
    coordinates = np.column_stack((s, t + 0.4 * s * t, 0.3 * s * t))[:, :ambient]
    derivatives = P2.tabulate(1, points)[1:, :, :, 0].transpose(1, 2, 0)
    rt = RT.tabulate(1, points)
    dg = DG.tabulate(1, points)[:, :, :, 0]

    for sign in (1, -1):
        # Reflection reverses the signed Piola determinant only for square maps.
        data = coordinates.copy()
        data[:, 0] *= sign
        J = data.T @ derivatives
        JT = J.transpose(0, 2, 1)
        scale = np.linalg.det(J) if ambient == 2 else np.sqrt(np.linalg.det(JT @ J))
        measure = weights * abs(scale)

        values = rt[0] @ JT / scale[:, None, None]
        div = (rt[1, :, :, 0] + rt[2, :, :, 1]) / scale[:, None]
        mass = np.einsum("q,qia,qja->ij", measure, values, values)
        coupling = np.einsum("q,qi,qj->ij", measure, dg[0], div)
        expected = np.block([[mass, coupling.T], [coupling, np.zeros((DG.dim, DG.dim))]])
        np.testing.assert_allclose(mixed(data), expected, atol=1e-6, rtol=1e-6)

        gradients = dg[1:].transpose(1, 2, 0) @ np.linalg.pinv(J)
        stiffness = np.einsum("q,qia,qja->ij", measure, gradients, gradients)
        np.testing.assert_allclose(poisson(data), stiffness, atol=1e-6, rtol=1e-6)


def test_coordinate_derivative():
    triangle = basix.CellType.triangle
    K = cell(triangle)
    P = basix.create_element(basix.ElementFamily.P, triangle, 1)
    V = function_space(K, P)
    X = tensor_product(V, value_space((2,)))
    x, h = function(X, "x"), function(X, "h")
    u, v = function(V, "u"), function(V, "v")
    body = integrate(grad(u, x) @ grad(v, x), x)
    derivative = directional_derivative(body, x, h)
    local = discretise(form(derivative, v, u))
    rule = basix.make_quadrature(triangle, degree=2)
    direct, tables = tabulate(local, rule=rule)
    symbolic, expected = tabulate(apply_quadrature(local, rule))
    assert direct == symbolic

    for key in tables:
        np.testing.assert_array_equal(tables[key], expected[key])

    with pytest.raises(ValueError, match="weights"):
        tabulate(local, rule=(rule[0], rule[1][:-1]))
