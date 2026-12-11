# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

# %% [markdown]
"""# Evaluate a squared P1 field on the reference interval"""

# %%
import basix
import jax
import numpy as np

from uflx.calculus import coordinate, gradient
from uflx.forms import function
from uflx.geometry import domain_map, euclidean_space
from uflx.passes import apply_gradients
from uflx.tensors import index
from uflx_basix.cells import cell, create_topology
from uflx_basix.spaces import function_space
from uflx_extensions.literals import table
from uflx_extensions.quadrature import evaluate_at_points, weighted_sum
from uflx_extensions.runtime_arrays import runtime_array, runtime_extent
from uflx_jax_compiler.interpreter import trace

jax.config.update("jax_enable_x64", True)

topology = create_topology(basix.CellType.interval)
(K,) = topology.cell_types
p1 = basix.create_element(basix.ElementFamily.P, K.cell_type, 1)
(U,) = function_space(topology, p1)
u = function(U, "u")
q = index("q")
dofs = np.array([2.0, 4.0])  # u(x) = 2 + 2x

# %% [markdown]
# ## Fixed reference points

# %%
fixed_values = evaluate_at_points(u * u, np.array([[0.25], [0.75]]), q)
sample_fixed = jax.jit(trace(fixed_values, u))
print(sample_fixed(dofs))  # [6.25, 12.25]

# %% [markdown]
# ## Runtime reference points

# %%
points = runtime_array("points", (runtime_extent("n"), K.dimension), dtype=np.float64)
runtime_values = evaluate_at_points(u * u, points, q)
sample_runtime = jax.jit(trace(runtime_values, u, points))
print(sample_runtime(dofs, np.array([[0.0], [0.5], [1.0]])))  # [4, 9, 16]

# %% [markdown]
# ## Sample only x on a product of two intervals

# %%
Ix = cell(basix.CellType.interval, label="x")
Iy = cell(basix.CellType.interval, label="y")
xy = coordinate((Ix, Iy))
rows = table([[0.25], [0.75]])
xq = domain_map(euclidean_space((0,)), rows[q], Ix)
samples = evaluate_at_points(xy[0] * xy[1], xq)
moment = weighted_sum(samples, [0.5, 0.5], q)  # y / 2
dy = apply_gradients(gradient(moment, Iy))
print(trace(dy, Iy)([0.3]))  # [0.5]
