# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

# %% [markdown]
"""# Tensor-product mass matrix on a physical prism

Combine a triangular Raviart-Thomas basis with a discontinuous linear
basis on an interval. Treat the two components as a pair of L² fields
transported by composition. A three-dimensional H(div) flux would also
require an embedding into three components and a Piola transformation.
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

prism = cell(basix.CellType.prism)
triangle, interval = prism.factors
p1 = basix.create_element(basix.ElementFamily.P, prism.cell_type, 1)
space = euclidean_space((3,))
X = tensor_product(function_space(create_topology(prism), p1), space)
x = function(X, "x")
mesh = create_mesh(x, space)

rt = basix.create_element(basix.ElementFamily.RT, triangle.cell_type, 1)
dg = basix.create_element(basix.ElementFamily.P, interval.cell_type, 1, discontinuous=True)
V_ref = tensor_product(function_space(triangle, rt), function_space(interval, dg))
V = MappedSpace(V_ref, mesh, transformation_law((), 0))

# %% [markdown]
# Write the dot product on the physical mesh. Lowering pulls the integral
# back to the reference prism and supplies the volume factor.

# %%
u, v = function(V, "u"), function(V, "v")
a = integral(v @ u, mesh)
a_ref = lower(a)

# %% [markdown]
# On this affine prism, degree two on each factor integrates the products
# of the linear basis functions. Supply the rules in prism factor order.

# %%
triangle_rule = basix.make_quadrature(triangle.cell_type, degree=2)
interval_rule = basix.make_quadrature(interval.cell_type, degree=2)
a_q = apply_quadrature(a_ref, (triangle_rule, interval_rule))
mass = form(a_q, (v, u))
assemble = trace(mass, x)

vertices = basix.geometry(prism.cell_type) * np.array([2.0, 3.0, 4.0])
M = assemble(vertices)
print(M)
