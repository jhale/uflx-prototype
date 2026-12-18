# Copyright (C) 2026 Jack S. Hale
#
# SPDX-License-Identifier: MIT

import numpy as np

from examples.subspace_correction import assemble_vector, correction, poisson_energy, variations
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
dofmap = ((None, 0), (0, 1), (1, 2), (2, None))
energy = poisson_energy(x, (0, 1, 3, 4, 7), dofmap)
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


def test_quadratic_shared_vertex_and_permuted_midpoints():
    # Basix orders endpoints before the midpoint. Global DOF 2 is shared.
    cells = ((None, 2, 1), (2, None, 0))
    E = poisson_energy(x, (0, 1, 4), cells, degree=2)
    r, a = variations(E, x)
    delta = correction(r, a, V.basis)

    # Independently scatter the exact P2 element matrices and loads.
    K = np.zeros((3, 3))
    f = np.zeros(3)
    for h, dofs in zip((1, 3), cells, strict=True):
        local = np.array([[7, 1, -8], [1, 7, -8], [-8, -8, 16]]) / (3 * h)
        load = h * np.array([1, 1, 4]) / 6
        for i, row in enumerate(dofs):
            if row is not None:
                f[row] += load[i]
                for j, col in enumerate(dofs):
                    if col is not None:
                        K[row, col] += local[i, j]
    np.testing.assert_allclose(
        trace(assemble_vector(r, V.basis), x)(state), f - K @ state, atol=1e-5
    )
    np.testing.assert_allclose(trace(delta, x)(state), (f - K @ state) / K.diagonal(), atol=1e-6)
