# Copyright (C) 2026 Jack S. Hale
#
# SPDX-License-Identifier: MIT
"""Steady heat conduction across a copper-ceramic interface on one marked mesh.

Run in serial with the dependencies of poisson_dolfinx.py and SciPy.
UFLx compiles the volume forms. FFCx compiles the four interior-facet blocks.
Temperatures are prescribed at the left and right ends. The other edges are
insulated, and the ceramic has a uniform heat source.
"""

import basix
import jax
import numpy as np
import ufl
from dolfinx import fem, mesh
from mpi4py import MPI
from scipy.sparse import block_array
from scipy.sparse.linalg import spsolve

import uflx_dolfinx
from uflx.calculus import gradient, integral
from uflx.forms import form, function
from uflx_extensions.quadrature import apply_quadrature
from uflx_jax_compiler.passes import lower

jax.config.update("jax_enable_x64", True)

# Mark both halves of a unit square. Cell and facet indices below belong to
# this parent mesh. Each material space has its own DOFs at the contact.
square = mesh.create_unit_square(MPI.COMM_SELF, 8, 8)
topology = square.topology
tdim, fdim = topology.dim, topology.dim - 1
cells = np.arange(topology.index_map(tdim).size_local, dtype=np.int32)
COPPER, CERAMIC = 1, 2
material = np.full(cells.size, CERAMIC, dtype=np.int32)
material[mesh.locate_entities(square, tdim, lambda x: x[0] <= 0.5)] = COPPER
tags = mesh.meshtags(square, tdim, cells, material)
copper_cells, ceramic_cells = tags.find(COPPER), tags.find(CERAMIC)

copper, copper_map, _, _ = mesh.create_submesh(square, tdim, copper_cells)
ceramic, ceramic_map, _, _ = mesh.create_submesh(square, tdim, ceramic_cells)
Vc = fem.functionspace(copper, ("Lagrange", 1))
Vk = fem.functionspace(ceramic, ("Lagrange", 1))

topology.create_connectivity(tdim, fdim)
topology.create_connectivity(fdim, tdim)
copper_facets = mesh.compute_incident_entities(topology, copper_cells, tdim, fdim)
ceramic_facets = mesh.compute_incident_entities(topology, ceramic_cells, tdim, fdim)
contact = np.intersect1d(copper_facets, ceramic_facets)
pairs = fem.compute_integration_domains(fem.IntegralType.interior_facet, topology, contact)
pairs = pairs.reshape(-1, 4)
# Each row is (cell, local facet, cell, local facet). Make copper the + side.
swap = material[pairs[:, 0]] == CERAMIC
pairs[swap] = pairs[swap][:, [2, 3, 0, 1]]

k_copper, k_ceramic, h, source = 400.0, 2.0, 1000.0, 10.0
hot, cold = 400.0, 300.0


def diffusion(V, conductivity):
    space = uflx_dolfinx.functionspace(V)
    u, v = function(space, "u"), function(space, "v")
    domain = v.domain
    k = uflx_dolfinx.Constant(V.mesh, np.float64(conductivity), name="k")
    a = integral(k * (gradient(v, domain) @ gradient(u, domain)), domain)
    rule = basix.make_quadrature(V.mesh.basix_cell(), degree=2)
    stiffness = uflx_dolfinx.form(form(apply_quadrature(lower(a), *rule), (v, u)))
    return fem.assemble_matrix(stiffness).to_scipy()


Ac, Ak = diffusion(Vc, k_copper), diffusion(Vk, k_ceramic)
v = function(uflx_dolfinx.functionspace(Vk), "v")
q = uflx_dolfinx.Constant(ceramic, np.float64(source), name="q")
rule = basix.make_quadrature(ceramic.basix_cell(), degree=2)
L = form(apply_quadrature(lower(integral(q * v, v.domain)), *rule), (v,))
bk = fem.assemble_vector(uflx_dolfinx.form(L)).array.copy()

# Expand h (uc - uk) (vc - vk) into four blocks. Each call to fem.form
# compiles a UFCx interior-facet kernel with the parent-to-material bindings.
dS = ufl.Measure("dS", domain=square, subdomain_data=[(1, pairs.ravel())])
uc, vc = ufl.TrialFunction(Vc)("+"), ufl.TestFunction(Vc)("+")
uk, vk = ufl.TrialFunction(Vk)("-"), ufl.TestFunction(Vk)("-")


def contact_block(integrand):
    a = fem.form(h * integrand * dS(1), entity_maps=[copper_map, ceramic_map])
    return fem.assemble_matrix(a).to_scipy()


A = block_array(
    [
        [Ac + contact_block(vc * uc), contact_block(-vc * uk)],
        [contact_block(-vk * uc), Ak + contact_block(vk * uk)],
    ],
    format="csr",
)
b = np.concatenate((np.zeros(Ac.shape[0]), bk))

# Eliminate prescribed temperatures from the serial block system.
left = fem.locate_dofs_geometrical(Vc, lambda x: np.isclose(x[0], 0))
right = fem.locate_dofs_geometrical(Vk, lambda x: np.isclose(x[0], 1))
fixed = np.concatenate((left, Ac.shape[0] + right))
free = np.setdiff1d(np.arange(b.size), fixed)
T = np.zeros_like(b)
T[left], T[Ac.shape[0] + right] = hot, cold
T[free] = spsolve(A[free][:, free], b[free] - A[free][:, fixed] @ T[fixed])
Tc, Tk = np.split(T, [Ac.shape[0]])


def mean_contact_temperature(V, values):
    points = V.tabulate_dof_coordinates()
    dofs = np.flatnonzero(np.isclose(points[:, 0], 0.5))
    dofs = dofs[np.argsort(points[dofs, 1])]
    # The contact has unit length and each trace is piecewise linear.
    return np.trapezoid(values[dofs], points[dofs, 1])


jump = mean_contact_temperature(Vc, Tc) - mean_contact_temperature(Vk, Tk)
# The 1D heat balance gives the flux entering the ceramic at x = 1/2.
width = 0.5
flux = (hot - cold - source * width**2 / (2 * k_ceramic)) / (
    width / k_copper + 1 / h + width / k_ceramic
)
np.testing.assert_allclose(jump, flux / h, atol=1e-10, rtol=0)
print(f"Mean temperature jump: {jump:.8f} K")
