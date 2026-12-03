# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

# %% [markdown]
"""# A scalar unknown on the mesh skeleton

Couple a linear field on a triangle to an independent linear field on one
facet. The facets of a triangle are its edges. The assembler selects the
facet and the DoF handler supplies the global degrees of freedom.
"""

# %%
import basix
import numpy as np

from uflx.calculus import integral
from uflx.forms import form, function
from uflx.geometry import create_mesh, euclidean_space, pull_back, side_domain, side_map
from uflx.passes import lower
from uflx_basix.cells import create_topology
from uflx_basix.facets import reference_inclusion
from uflx_basix.quadrature import apply_quadrature
from uflx_basix.spaces import function_space
from uflx_extensions.runtime_arrays import runtime_array
from uflx_jax_compiler import trace

triangle = basix.CellType.triangle
P = basix.ElementFamily.P
p1 = basix.create_element(P, triangle, 1)
T = create_topology(triangle)
x = function(function_space(T, p1, shape=(2,)), "x")
cell_mesh = create_mesh(x, euclidean_space(2))
cell = cell_mesh[0]

# %% [markdown]
# The assembler supplies the local facet number and the permutation taking
# points from the facet's orientation into the parent cell's local ordering.

# %%
local_facet = runtime_array("entity_local_index", shape=(1,), dtype=np.int32)
permutation = runtime_array("quadrature_permutation", shape=(1,), dtype=np.uint8)
inclusion = reference_inclusion(
    cell.reference_cell, dimension=1, local_entity=local_facet[0], permutation=permutation[0]
)
reference_facet_cell = inclusion.parameter_domain
side_entry = (cell, inclusion)

# The facet mesh inherits its coordinates from the selected parent cell.
facet_mesh = side_domain(cell_mesh, create_topology(reference_facet_cell), side_entry)
# The side map selects the parent cell from which to read a field.
facet_to_parent = side_map(facet_mesh, side_entry)

V = function_space(cell_mesh, basix.create_element(P, triangle, 1, discontinuous=True))
M = function_space(
    facet_mesh, basix.create_element(P, reference_facet_cell.cell_type, 1, discontinuous=True)
)
u, v = function(V, "u"), function(V, "v")
lam, mu = function(M, "lambda"), function(M, "mu")

# %% [markdown]
# The cell field and the skeleton field have independent coefficients. Only
# the cell trial and test functions need pulling back to the facet.

# %%
a_K = integral(u * v, cell_mesh)
L_K = integral(v, cell_mesh)
u_facet = pull_back(u, facet_to_parent)
v_facet = pull_back(v, facet_to_parent)
a_F = integral((u_facet - lam) * (v_facet - mu), facet_mesh)

cell_rule = basix.make_quadrature(triangle, 2)
facet_rule = basix.make_quadrature(reference_facet_cell.cell_type, 2)
cell_matrix = trace(form(apply_quadrature(lower(a_K), *cell_rule), (v, u)), x)
cell_load = trace(form(apply_quadrature(lower(L_K), *cell_rule), (v,)), x)
facet_matrix = trace(
    form(apply_quadrature(lower(a_F), *facet_rule), ((v, mu), (u, lam))),
    x,
    local_facet,
    permutation,
)

# %% [markdown]
# Evaluate one cell-facet incidence on the unit triangle. Each axis of the
# facet matrix contains the three cell DOFs followed by the two facet DOFs.

# %%
vertices = basix.cell.geometry(triangle)
facet_number = np.array([0], dtype=np.intc)
reverse = np.array([1], dtype=np.uint8)
A = np.asarray(facet_matrix(vertices, facet_number, reverse))

# u(x,y) = x + 2y has values [0,1,2] at the three triangle vertices.
# In reversed order the hypotenuse runs from (0,1) to (1,0).
matching = np.array([0.0, 1.0, 2.0, 2.0, 1.0])
mismatched = np.array([0.0, 1.0, 2.0, 1.0, 2.0])
np.testing.assert_allclose(A @ matching, 0, atol=1e-6)
np.testing.assert_allclose(mismatched @ A @ mismatched, np.sqrt(2) / 3, atol=1e-6)
print("Cell matrix:\n", cell_matrix(vertices))
print("Unit load:", cell_load(vertices))
print("Facet matrix:\n", A)
