# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

# %% [markdown]
"""# A surface H(curl) mass matrix

Assemble the mass matrix of a lowest-order Nédélec space on two triangles
meeting along a fold in three dimensions. The shared degree of freedom is
the circulation along their common edge. Both cells must interpret its sign
with respect to the same edge direction.
"""

# %%
import basix
import jax
import jax.numpy as jnp
import numpy as np

from uflx.binding import replace
from uflx.calculus import curl, integral
from uflx.forms import form, function, function_space, tensor_product, value_space
from uflx.geometry import domain
from uflx_basix.cells import cell
from uflx_basix.discretisation import discretise, dofs, tabulate
from uflx_basix.reconstruction import pull_back
from uflx_basix.spaces import function_space as basis_space
from uflx_jax_compiler.interpreter import trace

# %% [markdown]
# The surface is two-dimensional. Its tangential fields have three ambient
# components and their intrinsic curl is a scalar.

# %%
D = domain("Γ", 2, 3)
V = function_space("V", D, (3,))
u, v = function(V, "u"), function(V, "v")
mass = form(integral(v @ u, D), v, u)
flux = form(integral(curl(u), D), u)

# %% [markdown]
# The Nédélec element supplies the covariant Piola transformation. It maps
# each two-component reference vector to the tangent plane by the transpose
# of the Jacobian pseudoinverse.

# %%
triangle = basix.CellType.triangle
p1 = basix.create_element(basix.ElementFamily.P, triangle, 1)
X = tensor_product(basis_space(cell(triangle), p1), value_space((3,)))
x = function(X, "x")
Vh = basis_space(D, basix.create_element(basix.ElementFamily.N1E, triangle, 1))
rule = basix.make_quadrature(triangle, degree=2)


def cell_kernel(a):
    a_ref = pull_back(replace(a, {V: Vh}), x)
    expr, tables = tabulate(discretise(a_ref), rule=rule)
    kernel = trace(expr, dofs(x), *tables)
    return lambda coordinates: kernel(coordinates, *tables.values())


cell_matrix = cell_kernel(mass)
cell_flux = cell_kernel(flux)

# %% [markdown]
# Orient each global edge from the smaller vertex index to the larger.
# Basix gives the directed reference edges in local degree-of-freedom order
# for this element. On the shared edge the first triangle uses 1 → 2 and
# the second uses 2 → 1. Compute the local-to-global edge numbers and signs
# once from the face connectivity. They can be reused when the vertices move.

# %%
vertices = np.array([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (1.0, 1.0, 1.0)])
faces = np.array([(0, 1, 2), (2, 1, 3)])
directed_edges = faces[:, basix.topology(triangle)[1]]
signs = np.where(directed_edges[..., 0] < directed_edges[..., 1], 1, -1)
edges, indices = np.unique(
    np.sort(directed_edges, axis=-1).reshape(-1, 2), axis=0, return_inverse=True
)
edge_dofs = indices.reshape(signs.shape)

# %% [markdown]
# With connectivity fixed, the compiled assembler takes only vertex coordinates.
# Apply the edge signs on both matrix axes and sum the shared entries.


# %%
@jax.jit
def assemble(vertices):
    local = jax.vmap(cell_matrix)(vertices[faces])
    oriented = signs[:, :, None] * local * signs[:, None, :]
    matrix = jnp.zeros((len(edges), len(edges)), dtype=local.dtype)
    return matrix.at[edge_dofs[:, :, None], edge_dofs[:, None, :]].add(oriented)


A = assemble(vertices)

# %% [markdown]
# For the potential φ = x + 2y, the circulation of its surface gradient
# along each oriented edge is the difference of endpoint values. This field
# belongs to the discrete space on both affine faces. Its squared norm is 5
# on the horizontal face and 2 on the face with normal (-1, -1, 1)/√3.
# Their areas are 1/2 and √3/2, respectively.

# %%
potential = vertices[:, 0] + 2 * vertices[:, 1]
circulations = potential[edges[:, 1]] - potential[edges[:, 0]]
energy = circulations @ A @ circulations
np.testing.assert_allclose(energy, 2.5 + np.sqrt(3), rtol=1e-6)
print("Surface gradient energy", energy)

# %% [markdown]
# On each triangle, curl is a scalar with the sign set by the local vertex
# order. The assembler supplies the edge signs as above. Stokes' theorem
# gives the integrated curl as the circulation around the oriented boundary.
# For the gradient used here it vanishes on each face.

# %%
local_flux = jax.vmap(cell_flux)(vertices[faces])
np.testing.assert_allclose(local_flux, [[1, -1, 1], [1, -1, 1]], atol=1e-6)
np.testing.assert_allclose((local_flux * signs * circulations[edge_dofs]).sum(axis=1), 0, atol=1e-6)
