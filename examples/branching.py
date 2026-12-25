# Copyright (C) 2026 Jack S. Hale
#
# This file is part of UFLx (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier: MIT

# %% [markdown]
r"""# Diffusion at a Y-junction

Three intervals meet at a point J. Each branch carries a linear potential
and J carries its own scalar unknown, λ. The junction conditions are

```{math}
u_0(J)=u_1(J)=u_2(J)=\lambda, \qquad q_0+q_1+q_2=0.
```

For unit diffusivity, each signed flux is the component of the diffusive
flux along the branch's outward conormal at J. Positive flux leaves the
branch through J. The assembler supplies the three incident cells and
the local endpoint number of J on each one.
"""

# %%
import basix
import numpy as np

from uflx.calculus import gradient, integral
from uflx.forms import function, tensor_product, value_space
from uflx.geometry import conormal, create_mesh, induced_side, pull_back, side_map
from uflx.passes import lower
from uflx.tensors import tensor
from uflx_basix.cells import create_topology
from uflx_basix.facets import reference_facet_normal, subentity
from uflx_basix.spaces import function_space
from uflx_extensions.runtime_arrays import runtime_array
from uflx_jax_compiler.interpreter import trace

interval = basix.CellType.interval
point = basix.CellType.point
branch_topology = create_topology(interval, interval, interval)
junction_topology = create_topology(point)

p1 = basix.create_element(basix.ElementFamily.P, interval, 1)
p0 = basix.create_element(basix.ElementFamily.P, point, 0)
branch_elements = (p1,) * len(branch_topology.cell_types)
plane = value_space((2,))
X = tensor_product(function_space(branch_topology, *branch_elements), plane)
x = function(X, "x")
branches = create_mesh(x)

# Each branch supplies a local endpoint. The first fixes the junction's position.
local_endpoints = runtime_array("local_endpoints", (3,), dtype=np.int32)
ends = tuple(
    subentity(branch, dimension=0, local_entity=local_endpoints[i])
    for i, branch in enumerate(branches)
)
first = induced_side(junction_topology, ends[0])
junction = first.source
sides = (first, *(side_map(junction, end) for end in ends[1:]))

V = function_space(branches, *branch_elements)
M = function_space(junction, p0)
u = function(V, "u")
lam = function(M, "lambda")

# %% [markdown]
# Keep each of the three potential mismatches. Kirchhoff's law gives just
# one flux equation, with each branch using its own outward conormal.

# %%
diffusive_flux = -gradient(u, branches)
mismatches = []
outflows = []
for i, side in enumerate(sides):
    normal = conormal(side, reference_facet_normal(branches[i].source, local_endpoints[i]))

    mismatches.append(pull_back(u, side) - lam)
    outflows.append(pull_back(diffusive_flux, side) @ normal)

q0, q1, q2 = outflows
conditions = tensor((*mismatches, q0 + q1 + q2))
# Integration over a single point evaluates the four conditions at J.
junction_residual = trace(lower(integral(conditions, junction)), x, u, lam, local_endpoints)

# %% [markdown]
# The branches have lengths 2, 1.25 and 2.5. For a linear profile the
# outward diffusive flux at J equals (outer potential - junction potential)
# divided by the branch length. J is endpoint 1 on branch 0 and endpoint 0
# on branches 1 and 2.

# %%
J = (0.0, 0.0)
vertices = np.array([(-2.0, 0.0), J, J, (0.75, 1.0), J, (1.5, -2.0)])
endpoints = np.array([1, 0, 0], dtype=np.int32)
junction_value = np.array([1.0])
values = np.array([7.0, 1.0, 1.0, -0.25, 1.0, -4.0])
residual = junction_residual(vertices, values, junction_value, endpoints)
np.testing.assert_allclose(residual, np.zeros(4), atol=1e-6)

# Isolate each branch's flux by making the other two potentials constant.
for i, expected in enumerate((3.0, -1.0, -2.0)):
    isolated = np.full_like(values, junction_value[0])
    branch_dofs = slice(2 * i, 2 * i + 2)
    isolated[branch_dofs] = values[branch_dofs]
    np.testing.assert_allclose(
        junction_residual(vertices, isolated, junction_value, endpoints),
        [0.0, 0.0, 0.0, expected],
        atol=1e-6,
    )

# Shift branch 1 by a constant: only its potential mismatch changes.
shifted = values.copy()
shifted[2:4] += 1.0
np.testing.assert_allclose(
    junction_residual(vertices, shifted, junction_value, endpoints), [0, 1, 0, 0], atol=1e-6
)

# Reverse branch 1's local ordering, including its geometry and field DOFs.
reversed_order = [0, 1, 3, 2, 4, 5]
reversed_endpoints = np.array([1, 1, 0], dtype=np.int32)
np.testing.assert_allclose(
    junction_residual(
        vertices[reversed_order], shifted[reversed_order], junction_value, reversed_endpoints
    ),
    [0, 1, 0, 0],
    atol=1e-6,
)
print("Junction residual for outward fluxes (3, -1, -2):", np.asarray(residual))
