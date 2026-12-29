# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

# %% [markdown]
r"""# Durán-Liberman shear reduction

Cell-local Durán-Liberman shear reduction on an affine physical triangle.

We use the FEniCS-Shells convention $\nabla w - \theta$. The lowest-order Basix
Nédélec element samples the tangential component at each edge midpoint. This
uses midpoint quadrature for the edge integrals of a quadratic rotation.

Assemble the mixed cell stiffness matrix induced by the reduced Reissner-Mindlin
shear energy.
"""

# %%
import basix
import jax
import jax.numpy as jnp
import numpy as np

from uflx.binding import replace
from uflx.calculus import gradient, integral
from uflx.forms import form, function, function_space, tensor_product, value_space
from uflx.geometry import domain
from uflx_basix.cells import cell
from uflx_basix.discretisation import discretise, dofs, tabulate_blocks
from uflx_basix.interpolation import interpolate
from uflx_basix.reconstruction import pull_back
from uflx_basix.spaces import function_space as basis_space
from uflx_jax_compiler.interpreter import trace

D = domain("Ω", 2, 2)
plane = value_space((2,))
W = function_space("W", D, ())
V = function_space("V", D, ())
R = tensor_product(V, plane)
S = function_space("S", D, (2,))

w, theta = function(W, "w"), function(R, "theta")
v, eta = function(W, "v"), function(R, "eta")

# %% [markdown]
# Write $\gamma(w,\theta) = \nabla w - I_{N1E}\theta$. Since $\gamma$ is linear,
# the second variation of $E = \tfrac12 \int |\gamma|^2$ pairs the reduced
# shears of the test and trial fields.


# %%
def reduced_shear(w, theta):
    return gradient(w) - interpolate(theta, S)


shear = reduced_shear(v, eta) @ reduced_shear(w, theta)
a = form(integral(shear, D), (v, eta), (w, theta))

# %% [markdown]
# Choose P1 displacements, vector P2 rotations and a Nédélec interpolant.
# The interpolation points belong to the element. The cell quadrature
# integrates the product of the resulting affine shears.

# %%
triangle = basix.CellType.triangle
P1 = basix.create_element(basix.ElementFamily.P, triangle, 1)
P2 = basix.create_element(basix.ElementFamily.P, triangle, 2)
N1E = basix.create_element(basix.ElementFamily.N1E, triangle, 1)
x_ref = function(tensor_product(basis_space(cell(triangle), P1), plane), "x")
Wh = basis_space(D, P1)
Vh = basis_space(D, P2)
Sh = basis_space(D, N1E)

a_h = replace(a, {W: Wh, V: Vh, S: Sh})
a_ref = pull_back(a_h, x_ref)
local = discretise(a_ref)
rule = basix.make_quadrature(triangle, degree=2)
blocks, tables = tabulate_blocks(local, rule=rule)
rows, columns = local.opened.arguments
kernels = {key: trace(block, dofs(x_ref), *tables) for key, block in blocks.items()}


@jax.jit
def cell_matrix(vertices):
    def block(row, col):
        values = kernels[row, col](vertices, *tables.values())
        return values.reshape(np.prod(row.value_shape), np.prod(col.value_shape))

    return jnp.block([[block(row, col) for col in columns] for row in rows])


# The cell map is (r, s) -> (2r + 2s, s). Supply physical nodal values
# of w = x and theta = (x² - y, x) on the skew triangle.
def physical_nodes(element):
    r, s = element.points.T
    return np.column_stack((2 * r + 2 * s, s))


vertices = physical_nodes(P1)
w_values = vertices[:, 0]
x, y = physical_nodes(P2).T
theta_values = np.column_stack((x**2 - y, x))
A = cell_matrix(vertices)
print("Cell shear stiffness matrix", A)

# %% [markdown]
# Each matrix axis starts with the three displacement DOFs, followed by the
# two rotation components at each of the six P2 nodes. For these nodal values,
# the interpolated rotation is $(1-y, x)$, so the reduced shear is $(y, -x)$.
# Its energy on the physical triangle is $\tfrac12 \int (x^2 + y^2) = 13/12$.

# %%
coefficients = np.concatenate((w_values, theta_values.ravel()))
assert A.shape == (15, 15)
np.testing.assert_allclose(A, A.T, atol=1e-6)
np.testing.assert_allclose(coefficients @ A @ coefficients / 2, 13 / 12, rtol=1e-6)
