# Copyright (C) 2026 Jack S. Hale
#
# SPDX-License-Identifier: MIT

# %% [markdown]
"""# One Jacobi step without a stiffness matrix

For symmetric A, the energy is E(x) = xᵀAx / 2 - bᵀx. How do we get the
Jacobi correction (b - Ax)ᵢ / Aᵢᵢ using only E?

Vary just coefficient i. The slope of the energy gives (Ax - b)ᵢ.
Differentiate once more in the same direction to get Aᵢᵢ.
"""

# %%

import basix
import numpy as np

from uflx.arithmetic import num
from uflx.calculus import directional_derivative, gradient, integral
from uflx.forms import function
from uflx.geometry import create_mesh, euclidean_space, push_forward
from uflx.passes import apply_derivatives, lower
from uflx.tensors import component_tensor, index, index_sum, inverse, tensor, transpose
from uflx_basix.basis import BasixBasis
from uflx_basix.cells import create_topology
from uflx_basix.spaces import function_space
from uflx_extensions.literals import table
from uflx_extensions.quadrature import apply_quadrature
from uflx_jax_compiler.interpreter import trace


def jacobi(energy, x):
    """Return the correction to add to the current coefficients x."""
    i = index("i")
    e_i = x.space.basis[i]

    slope = directional_derivative(energy, x, e_i)
    residual_i = -slope
    diagonal_i = directional_derivative(slope, x, e_i)

    # Collect the scalar correction for each i into a vector.
    correction = component_tensor(residual_i / diagonal_i, (i,))
    return apply_derivatives(correction)


# %% [markdown]
# ## Build the energy for a Poisson problem
#
# Solve -u″ = 1 with zero values at both ends. On each interval the
# energy density is |grad u|² / 2 - u. Neighbouring cells use the same
# coefficient at their shared vertex. By summing the energies first,
# we include both cells in the slope and curvature at that vertex.


# %%
def poisson_energy(x, vertices, dofmap, degree=1):
    """Integrate the energy of the finite element field with coefficients x."""
    cell = basix.CellType.interval
    topology = create_topology(cell)
    p1 = basix.create_element(basix.ElementFamily.P, cell, 1)
    geometry_basis = BasixBasis(function_space(topology, p1), 0)
    element = basix.create_element(basix.ElementFamily.P, cell, degree)
    rule = basix.make_quadrature(cell, 2 * degree)

    energy = num(0)
    for left, right, dofs in zip(vertices[:-1], vertices[1:], dofmap, strict=True):
        # Map the reference interval to [left, right].
        coordinates = table([[left, right]]) @ geometry_basis
        mesh = create_mesh(coordinates, euclidean_space((1,)))
        V = function_space(mesh, element)

        # Gather the coefficients and reconstruct the field on this cell.
        local = tensor(tuple(num(0) if d is None else x[d] for d in dofs))
        basis = BasixBasis(V.reference_space, 0)
        u = push_forward(local @ basis, mesh, V.law)

        grad_u = gradient(u, mesh)
        cell_energy = integral((grad_u @ grad_u) / num(2) - u, mesh)
        energy = energy + apply_quadrature(lower(cell_energy), *rule)
    return energy


# %% [markdown]
# ## Take a damped step from zero
#
# Four intervals give three unknowns. In the cell map, None fixes an
# endpoint to zero. For example, the first two cells both use x[0].
#
#     position       0 ─── 1 ───── 3 ─── 4 ─────── 7
#     field value    0    x[0]    x[1]  x[2]       0
#
# Check the first entry by hand. At zero, its two cells contribute
# 1/2 + 2/2 to the residual and 1/1 + 1/2 to the diagonal. Their ratio
# is 1, so damping gives a first entry of 2/3.

# %%
if __name__ == "__main__":
    vertices = (0, 1, 3, 4, 7)
    dofmap = ((None, 0), (0, 1), (1, 2), (2, None))
    x = function(euclidean_space((3,)), "x")
    energy = poisson_energy(x, vertices, dofmap)

    damping = num(2 / 3)
    step = x + damping * jacobi(energy, x)
    print("Jacobi", trace(step, x)(np.zeros(3)))


# %% [markdown]
# ## Extension — update two coefficients together
#
# Additive Schwarz replaces the scalar division with a small solve.
# Each row of R selects one coefficient in a patch. Its transpose
# puts the patch correction back into the global vector.


# %%
def schwarz(energy, x, patches):
    """Add the corrections from all patches, including their overlap."""
    k, i, j = index("k"), index("i"), index("j")
    R = patches[k]
    slope = directional_derivative(energy, x, R[i])
    curvature = directional_derivative(slope, x, R[j])

    residual = component_tensor(-slope, (i,))
    block = component_tensor(curvature, (i, j))
    local_correction = inverse(block) @ residual
    correction = index_sum(transpose(R) @ local_correction, (k,))
    return apply_derivatives(correction)


if __name__ == "__main__":
    # The middle coefficient belongs to both patches.
    e0, e1, e2 = np.eye(3)
    patches = table([[e0, e1], [e1, e2]])
    step = x + damping * schwarz(energy, x, patches)
    print("Schwarz", trace(step, x)(np.zeros(3)))
