# Copyright (C) 2026 Jack S. Hale
#
# SPDX-License-Identifier: MIT

import numpy as np

from examples.subspace_correction import correction, poisson_energy, variations
from uflx.arithmetic import num
from uflx.calculus import directional_derivative
from uflx.forms import function
from uflx.geometry import euclidean_space
from uflx.passes import apply_derivatives
from uflx_extensions.literals import table
from uflx_jax_compiler.interpreter import trace

# Interior rows for cell lengths 1, 2, 1, 3. Each row receives two contributions.
A = np.array([[1.5, -0.5, 0], [-0.5, 1.5, -1], [0, -1, 4 / 3]])
b = np.array([1.5, 1.5, 2.0])
V = euclidean_space((3,))
x = function(V, "x")
energy = poisson_energy(x, (1, 2, 1, 3))
state = np.array([0.25, -0.5, 0.75])


def test_jacobi_and_its_directional_derivative():
    r, a = variations(energy, x)
    step = x + num(2 / 3) * correction(r, a, V.basis)
    expected = state + (2 / 3) * (b - A @ state) / A.diagonal()
    np.testing.assert_allclose(trace(step, x)(state), expected, atol=1e-6)

    h = function(V, "h")
    tangent = apply_derivatives(directional_derivative(step, x, h))
    direction = np.array([1.0, 2.0, -1.0])
    expected = direction - (2 / 3) * (A @ direction) / A.diagonal()
    np.testing.assert_allclose(trace(tangent, x, h)(state, direction), expected, atol=1e-6)


def test_overlapping_subspaces():
    r, a = variations(energy, x)
    rows = np.eye(3)[[[0, 1], [1, 2]]]
    delta = correction(r, a, table(rows))
    expected = sum(R.T @ np.linalg.solve(R @ A @ R.T, R @ (b - A @ state)) for R in rows)
    np.testing.assert_allclose(trace(delta, x)(state), expected, atol=1e-6)


def test_coordinate_newton():
    r, a = variations(energy + x[1] ** num(4) / num(4), x)
    delta = correction(r, a, V.basis)
    rhs = b - A @ state
    rhs[1] -= state[1] ** 3
    diagonal = A.diagonal().copy()
    diagonal[1] += 3 * state[1] ** 2
    np.testing.assert_allclose(trace(delta, x)(state), rhs / diagonal, atol=1e-6)
