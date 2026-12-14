# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

# %% [markdown]
"""# Tensor-product mass matrix on a physical quadrilateral

Use a bilinear geometry map and a Q4 basis with 25 functions. The two
interval factors determine the local basis ordering on the quadrilateral.
"""

# %%
import basix
import numpy as np

from uflx.calculus import integral
from uflx.forms import form, function, tensor_product
from uflx.geometry import create_mesh, euclidean_space, transformation_law
from uflx.nodes import MappedSpace
from uflx.passes import lower
from uflx_basix.cells import cell, create_topology
from uflx_basix.spaces import function_space
from uflx_extensions.quadrature import apply_quadrature
from uflx_jax_compiler.interpreter import trace

quad = cell(basix.CellType.quadrilateral)
Ix, Iy = quad.factors
q1 = basix.create_element(basix.ElementFamily.P, quad.cell_type, 1)
plane = euclidean_space((2,))
X = tensor_product(function_space(create_topology(quad), q1), plane)
x = function(X, "x")
mesh = create_mesh(x, plane)

p4 = basix.create_element(basix.ElementFamily.P, Ix.cell_type, 4, basix.LagrangeVariant.gll_warped)
V_ref = tensor_product(function_space(Ix, p4), function_space(Iy, p4))
V = MappedSpace(V_ref, mesh, transformation_law((), 0))

# %% [markdown]
# Write the mass integral on the physical mesh. Lowering pulls it back to
# the reference square and supplies the varying area factor.

# %%
u, v = function(V, "u"), function(V, "v")
a = integral(v * u, mesh)
a_ref = lower(a)

# %% [markdown]
# The basis product has degree eight in each direction and the determinant
# adds at most one. Reuse the same rule on two independent interval axes.

# %%
rule = basix.make_quadrature(Ix.cell_type, degree=9)
a_q = apply_quadrature(a_ref, (rule, rule))
mass = form(a_q, (v, u))
assemble = trace(mass, x)

# The trapezoid has area 7.5. The entries sum to its area by partition of unity.
vertices = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 3.0], [3.0, 3.0]])
M = assemble(vertices)
print(M)
