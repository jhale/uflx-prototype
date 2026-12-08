# Copyright (C) 2026 Jack S. Hale
#
# SPDX-License-Identifier: MIT
"""Steady heat conduction across a copper-ceramic interface on one marked mesh.

Run in serial with the dependencies of poisson_dolfinx.py and SciPy.
UFLx describes the diffusion, source, and contact terms. TODOs mark the
domain of each material parameter and the missing interior-facet assembly.
Temperatures are prescribed at the left and right ends. The other edges are
insulated, and the ceramic has a uniform heat source.
"""

import basix
import jax
import numpy as np
from dolfinx import fem, mesh
from mpi4py import MPI
from scipy.sparse import block_diag
from scipy.sparse.linalg import spsolve

import uflx_dolfinx
from uflx.arithmetic import num
from uflx.calculus import gradient, integral
from uflx.forms import form, function
from uflx.geometry import pull_back, side_domain, side_map
from uflx_basix.cells import create_topology
from uflx_basix.facets import subentity
from uflx_extensions.quadrature import apply_quadrature
from uflx_extensions.runtime_arrays import runtime_array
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

k_copper, k_ceramic, conductance, source = 400.0, 2.0, 1000.0, 10.0
hot, cold = 400.0, 300.0


# Declare the temperature and test fields once on each physical material.
Sc, Sk = uflx_dolfinx.functionspace(Vc), uflx_dolfinx.functionspace(Vk)
uc, vc = function(Sc, "uc"), function(Sc, "vc")
uk, vk = function(Sk, "uk"), function(Sk, "vk")


def diffusion(k, u, v):
    domain = v.domain
    return integral(k * (gradient(v, domain) @ gradient(u, domain)), domain)


# TODO: Accept the symbolic domain in Constant and retain it during form
# construction. Use vc.domain for kc and vk.domain for kk and q.
kc = uflx_dolfinx.Constant(copper, np.float64(k_copper), name="kc")
kk = uflx_dolfinx.Constant(ceramic, np.float64(k_ceramic), name="kk")
q = uflx_dolfinx.Constant(ceramic, np.float64(source), name="q")
ac = diffusion(kc, uc, vc)
ak = diffusion(kk, uk, vk)
L = integral(q * vk, vk.domain)

# The two restrictions use the same physical point on the contact edge.
facets = runtime_array("entity_local_index", shape=(2,), dtype=np.int32)
perms = runtime_array("quadrature_permutation", shape=(2,), dtype=np.uint8)
ec = subentity(uc.domain[0], dimension=fdim, local_entity=facets[0], permutation=perms[0])
ek = subentity(uk.domain[0], dimension=fdim, local_entity=facets[1], permutation=perms[1])
G = side_domain(create_topology(basix.CellType.interval), ec)
mc, mk = side_map(G, ec), side_map(G, ek)


def jump(c, k):
    return pull_back(c, mc) - pull_back(k, mk)


# TODO: Use h = uflx_dolfinx.Constant(G, np.float64(conductance), name="h")
# once the adapter accepts a symbolic domain, including a side domain.
h = num(conductance)
ag = integral(h * jump(vc, vk) * jump(uc, uk), G)

cell_rule = basix.make_quadrature(square.basix_cell(), degree=2)
facet_rule = basix.make_quadrature(basix.CellType.interval, degree=2)
ac = form(apply_quadrature(lower(ac), *cell_rule), (vc, uc))
ak = form(apply_quadrature(lower(ak), *cell_rule), (vk, uk))
L = form(apply_quadrature(lower(L), *cell_rule), (vk,))
ag = form(apply_quadrature(lower(ag), *facet_rule), ((vc, vk), (uc, uk)))

Ac = fem.assemble_matrix(uflx_dolfinx.form(ac)).to_scipy()
Ak = fem.assemble_matrix(uflx_dolfinx.form(ak)).to_scipy()
bk = fem.assemble_vector(uflx_dolfinx.form(L)).array.copy()


def solve_temperature(A_contact):
    """Solve with the assembled contact matrix in (copper, ceramic) DOF order."""
    A = (block_diag((Ac, Ak), format="csr") + A_contact).tocsr()
    b = np.concatenate((np.zeros(Ac.shape[0]), bk))
    left = fem.locate_dofs_geometrical(Vc, lambda x: np.isclose(x[0], 0))
    right = fem.locate_dofs_geometrical(Vk, lambda x: np.isclose(x[0], 1))
    fixed = np.concatenate((left, Ac.shape[0] + right))
    free = np.setdiff1d(np.arange(b.size), fixed)
    T = np.zeros_like(b)
    T[left], T[Ac.shape[0] + right] = hot, cold
    T[free] = spsolve(A[free][:, free], b[free] - A[free][:, fixed] @ T[fixed])
    return np.split(T, [Ac.shape[0]])


# TODO(UFLx compiler): Emit ag as UFCx interior-facet code, binding facets and
# perms to the two entries of entity_local_index and quadrature_permutation.
# TODO(UFLx-DOLFINx adapter): Register the contact blocks on square using
# pairs, copper_map, and ceramic_map. Assemble A_contact in (Vc, Vk) order.
# Tc, Tk = solve_temperature(A_contact)
