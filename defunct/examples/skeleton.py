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

from uflx.binding import replace
from uflx.calculus import integral
from uflx.forms import form, function, function_space, tensor_product, value_space
from uflx.geometry import domain, facet, traces
from uflx_basix.cells import cell
from uflx_basix.discretisation import discretise, dofs, tabulate, tabulate_blocks
from uflx_basix.reconstruction import Side, pull_back
from uflx_basix.spaces import function_space as basis_space
from uflx_extensions.runtime_arrays import runtime_array
from uflx_jax_compiler.interpreter import trace

D = domain("Ω", 2, 2)
F = facet("F", D)
V = function_space("V", D, ())
M = function_space("M", F, ())
u, v = function(V, "u"), function(V, "v")
lam, mu = function(M, "lambda"), function(M, "mu")

# %% [markdown]
# Only the cell fields need a trace. The independent fields λ and μ already
# live on F. Each mixed argument pairs one cell field with one facet field.

# %%
(u_F,) = traces(u, F)
(v_F,) = traces(v, F)
a_K = form(integral(u * v, D), v, u)
L_K = form(integral(v, D), v)
a_F = form(integral((u_F - lam) * (v_F - mu), F), (v, mu), (u, lam))

# %% [markdown]
# Choose independent discontinuous P1 elements on the triangle and edge.
# The assembler selects the edge and its orientation at runtime.

# %%
triangle = basix.CellType.triangle
interval = basix.CellType.interval
P = basix.ElementFamily.P
Vh = basis_space(D, basix.create_element(P, triangle, 1, discontinuous=True))
Mh = basis_space(F, basix.create_element(P, interval, 1, discontinuous=True))
X = tensor_product(
    basis_space(cell(triangle), basix.create_element(P, triangle, 1)), value_space((2,))
)
x = function(X, "x")
local_facet = runtime_array("entity_local_index", shape=(1,), dtype=np.int32)
permutation = runtime_array("quadrature_permutation", shape=(1,), dtype=np.uint8)
side = Side(x, local_facet[0], permutation[0])

cell_rule = basix.make_quadrature(triangle, 2)
facet_rule = basix.make_quadrature(interval, 2)


def cell_kernel(a):
    local = discretise(pull_back(replace(a, {V: Vh}), x))
    expr, tables = tabulate(local, rule=cell_rule)
    kernel = trace(expr, dofs(x), *tables)
    return lambda vertices: kernel(vertices, *tables.values())


cell_matrix = cell_kernel(a_K)
cell_load = cell_kernel(L_K)

# %% [markdown]
# The mixed slots determine the block order. Tabulate the cell and facet
# basis functions together at the same oriented quadrature points.

# %%
a_ref = pull_back(replace(a_F, {V: Vh, M: Mh}), (side,))
local = discretise(a_ref)
blocks, tables = tabulate_blocks(local, rule=facet_rule)
rows, columns = local.opened.arguments
kernels = {
    key: trace(block, dofs(x), local_facet, permutation, *tables) for key, block in blocks.items()
}


def facet_matrix(vertices, number, orientation):
    args = vertices, number, orientation, *tables.values()
    return np.block([[kernels[row, col](*args) for col in columns] for row in rows])


# %% [markdown]
# Evaluate one cell-facet incidence on the unit triangle. Each axis of the
# facet matrix contains the three cell DOFs followed by the two facet DOFs.

# %%
vertices = basix.cell.geometry(triangle)
facet_number = np.array([0], dtype=np.int32)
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
