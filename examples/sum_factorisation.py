# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

# %% [markdown]
"""# Sum factorisation on a reference prism

Sample an RT-DG field on a grid of triangle and interval points. The UFLx
expression first contracts the DG index of the cell coefficients, then the
RT index. Each factor uses a native Basix basis table.
"""

# %%
import basix
import numpy as np

from uflx.forms import tensor_product
from uflx_basix.cells import create_topology
from uflx_basix.evaluation import evaluate_reference_field
from uflx_basix.spaces import function_space
from uflx_basix.tabulation import basis_table_requests
from uflx_extensions.runtime_arrays import runtime_array

triangle, interval = basix.CellType.triangle, basix.CellType.interval
rt = basix.create_element(basix.ElementFamily.RT, triangle, 1)
dg = basix.create_element(basix.ElementFamily.P, interval, 1, discontinuous=True)
V = function_space(create_topology(triangle), rt)
W = function_space(create_topology(interval), dg)
S = tensor_product(V, W)

C = runtime_array("cell_coefficients", (rt.dim, dg.dim), dtype=np.float64)
X = runtime_array("triangle_points", (4, 2), dtype=np.float64)
Z = runtime_array("interval_points", (3, 1), dtype=np.float64)
values = evaluate_reference_field(S, C, (X, Z))
assert values.value_shape == (4, 3, 2)

# %% [markdown]
# For RT basis values $R_{aic}$ and DG basis values $D_{bj}$, the two sums are
#
# $$T_{ib} = \sum_j C_{ij}D_{bj}, \qquad u_{abc} = \sum_i R_{aic}T_{ib}.$$
#
# The Basix layer can already identify and fill the two requested tables.

# %%
point_sets = {
    X: np.array([[0.1, 0.1], [0.4, 0.2], [0.2, 0.6], [0.3, 0.3]]),
    Z: np.array([[0.1], [0.5], [0.9]]),
}
tables = {
    request: request.element.tabulate(request.order, point_sets[request.point_source])
    for request in basis_table_requests(values)
}
for request, rows in tables.items():
    print(request.element.cell_type.name, rows.shape)
