# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

# %% [markdown]
"""# Discontinuous Galerkin Poisson

Tabulate cell and interior facet tensors for the symmetric interior penalty DG Poisson form.

The topology has two triangular cells and one quadrilateral cell. In cell order,
their coordinate elements are P1, P2 and Q2. The triangles share a straight
facet. The second triangle and the quadrilateral share both endpoints and the
midpoint of a curved facet. The triangle's exterior facet and the quadrilateral's
interior node can be displaced independently. The field elements are
discontinuous P1 on the triangles and discontinuous Q1 on the quadrilateral.

The example compares each interior facet tensor with the four independently
tabulated cell-pair blocks and checks the energy of
u(x, y) = x on the three cells and two interior facets of this patch.
"""

# %%
from itertools import combinations_with_replacement

import basix
import jax
import numpy as np

from uflx.arithmetic import num
from uflx.calculus import gradient, integral
from uflx.forms import apply, form, function
from uflx.geometry import conormal, create_mesh, euclidean_space, pull_back, side_domain, side_map
from uflx.passes import lower
from uflx_basix.cells import create_topology
from uflx_basix.facets import reference_facet_normal, subentity
from uflx_basix.forms import cell_form
from uflx_basix.spaces import function_space
from uflx_extensions.quadrature import apply_quadrature
from uflx_extensions.runtime_arrays import runtime_array
from uflx_jax_compiler.interpreter import trace

# Topological cells of the patch

triangle = basix.CellType.triangle
quadrilateral = basix.CellType.quadrilateral
interval = basix.CellType.interval
patch_topology = create_topology(triangle, triangle, quadrilateral)
facet_topology = create_topology(interval)

# Coordinate and field elements assigned to each cell

coordinate_degrees = (1, 2, 2)

family = basix.ElementFamily.P
plane = euclidean_space(2)
elements_by_cell = []
for cell, degree in zip(patch_topology.cell_types, coordinate_degrees, strict=True):
    coordinate_element = basix.create_element(family, cell.cell_type, degree)
    field_element = basix.create_element(family, cell.cell_type, 1, discontinuous=True)
    elements_by_cell.append((coordinate_element, field_element))

# Cells with the same coordinate and field elements share a kernel key.
cell_keys = tuple(dict.fromkeys(elements_by_cell))

# %% [markdown]
# ## Cell kernels

# %%
cell_kernels = {}
cell_spaces = {}
for cell_key in cell_keys:
    coordinate_element, field_element = cell_key
    cell_type = coordinate_element.cell_type

    topology = create_topology(cell_type)
    X = function_space(topology, coordinate_element, shape=(2,))
    x = function(X, "x")
    mesh = create_mesh(x, plane)

    V = function_space(mesh, field_element)
    cell_spaces[cell_key] = V
    u = function(V, "u")
    v = function(V, "v")

    grad_u = gradient(u, mesh)
    grad_v = gradient(v, mesh)
    volume = integral(grad_u @ grad_v, mesh)

    volume_ref = lower(volume)
    cell_rule = basix.make_quadrature(cell_type, degree=8)
    volume_sum = apply_quadrature(volume_ref, *cell_rule)
    volume_form = form(volume_sum, (v, u))
    evaluate_cell = trace(volume_form, x)
    cell_kernels[cell_key] = jax.jit(evaluate_cell)

# %% [markdown]
# ## Interior facet kernels
#
# Use the order of `cell_keys` to choose the plus and minus sides.

# %%
local_facets = runtime_array("entity_local_index", shape=(2,), dtype=np.int32)
permutations = runtime_array("quadrature_permutation", shape=(2,), dtype=np.uint8)

# All pairs share a reference interval. Arc length and DG terms have independent rules.
length_rule = basix.make_quadrature(interval, degree=8)
facet_rule = basix.make_quadrature(interval, degree=8)


def sipg_facet_integral(test, trial, plus_entry, minus_entry, facet_numbers):
    facet = side_domain(facet_topology, plus_entry)
    plus = side_map(facet, plus_entry)
    minus = side_map(facet, minus_entry)
    n_p = conormal(plus, reference_facet_normal(plus_entry[0].reference_cell, facet_numbers[0]))
    n_m = conormal(minus, reference_facet_normal(minus_entry[0].reference_cell, facet_numbers[1]))

    def jump(w_p, w_m):
        return pull_back(w_p, plus) * n_p + pull_back(w_m, minus) * n_m

    def avg_grad(w_p, w_m):
        g_p = pull_back(gradient(w_p, w_p.domain), plus)
        g_m = pull_back(gradient(w_m, w_m.domain), minus)
        return (g_p + g_m) / num(2)

    v_plus, v_minus = test
    u_plus, u_minus = trial
    jump_v = jump(v_plus, v_minus)
    jump_u = jump(u_plus, u_minus)
    avg_grad_v = avg_grad(v_plus, v_minus)
    avg_grad_u = avg_grad(u_plus, u_minus)

    length_ref = lower(integral(num(1), facet))
    length = apply_quadrature(length_ref, *length_rule)
    consistency = -(avg_grad_u @ jump_v) - (avg_grad_v @ jump_u)
    penalty = (num(10) / length) * (jump_u @ jump_v)
    return integral(consistency + penalty, facet)


facet_kernels = {}
facet_block_kernels = {}
for plus_key, minus_key in combinations_with_replacement(cell_keys, 2):
    plus_geometry, plus_field = plus_key
    minus_geometry, minus_field = minus_key
    plus_type = plus_geometry.cell_type
    minus_type = minus_geometry.cell_type

    topology = create_topology(plus_type, minus_type)
    X = function_space(topology, plus_geometry, minus_geometry, shape=(2,))

    x = function(X, "x")
    mesh = create_mesh(x, plane)

    V = function_space(mesh, plus_field, minus_field)

    u = function(V, "u")
    v = function(V, "v")

    # Select the shared facet using each cell's local numbering and orientation.
    plus_cell, minus_cell = mesh[0], mesh[1]
    facet_on_plus = subentity(
        plus_cell,
        dimension=mesh.dimension - 1,
        local_entity=local_facets[0],
        permutation=permutations[0],
    )
    facet_on_minus = subentity(
        minus_cell,
        dimension=mesh.dimension - 1,
        local_entity=local_facets[1],
        permutation=permutations[1],
    )

    facet_integral = sipg_facet_integral(
        (v, v), (u, u), facet_on_plus, facet_on_minus, local_facets
    )
    facet_ref = lower(facet_integral)
    facet_sum = apply_quadrature(facet_ref, *facet_rule)
    interior_facet_form = form(facet_sum, (v, u))
    # The selected facet and permutation determine the parent reference points at runtime.
    evaluate_facet = trace(interior_facet_form, x, local_facets, permutations)
    facet_kernels[plus_key, minus_key] = jax.jit(evaluate_facet)
    # Bind the test and trial axes to their cells independently (0 plus, 1 minus).
    for row in range(2):
        for col in range(2):
            block = cell_form(facet_sum, ((v, row), (u, col)))
            facet_block_kernels[plus_key, minus_key, row, col] = jax.jit(
                trace(block, x, local_facets, permutations)
            )

# Typical form compiler would hand off cell_kernels and facet_kernels to
# assembler at this point

# %% [markdown]
# ## Mesh geometry

# %%
# Set interface_offset to zero for a straight P2/Q2 facet. The other offsets
# are independent.
boundary_offset = 0.15
interface_offset = 0.08
quad_interior_offset = 0.03
nodes = np.array(
    [
        (0.0, 0.0),
        (1.0, 0.0),
        (0.0, 1.0),
        (-1.0, 0.0),
        (0.0, -1.0),
        (1.0, -1.0),
        (0.5, 0.5 + boundary_offset),  # Node 6 on the P2 exterior facet
        (0.0, 0.5),  # Node 7 lies halfway along the straight P1/P2 facet
        (0.5, interface_offset),  # Node 8 belongs to both sides of the curved P2/Q2 facet
        (0.5, -1.0),
        (0.0, -0.5),
        (1.0, -0.5),
        (0.5, -0.5 + quad_interior_offset),  # Node 12 affects only the quadrilateral interior
    ]
)

# Coordinate DOFs in Basix order. The P2 and Q2 maps give their shared facet opposite orientations.
geometry_dofmaps = (
    [2, 3, 0],
    [0, 1, 2, 6, 7, 8],
    [1, 0, 5, 4, 8, 11, 10, 9, 12],
)
cell_data = tuple(zip(elements_by_cell, geometry_dofmaps, strict=True))

# Each row gives the incident cells (+, -), their local facet numbers, and their permutations.
# Orient the straight facet from vertex 0 to 2 and the curved facet from vertex 0 to 1.
interior_facets = (
    ((0, 1), (1, 1), (1, 0)),
    ((1, 2), (2, 0), (0, 1)),
)

# %% [markdown]
# Tabulate the tensors and evaluate the patch energy for `u(x, y) = x`.

# %%
patch_energy = 0.0
x_dofs = []
for cell_index, (cell_key, dofs) in enumerate(cell_data):
    coordinates = nodes[dofs]
    cell_tensor = cell_kernels[cell_key](coordinates)
    print("Cell tensor", cell_index, cell_tensor)

    # The P1 and Q1 field DOFs are vertex values. Vertices come first in each geometry DOF map.
    _, field_element = cell_key
    cell_x = coordinates[: field_element.dim, 0]
    x_dofs.append(cell_x)
    patch_energy += cell_x @ cell_tensor @ cell_x

facet_tensors = {}
for (plus, minus), facet_numbers, permutation_codes in interior_facets:
    plus_key, plus_dofs = cell_data[plus]
    minus_key, minus_dofs = cell_data[minus]
    kernel = facet_kernels[plus_key, minus_key]
    coordinate_dofs = np.concatenate((nodes[plus_dofs], nodes[minus_dofs]))
    entity_local_index = np.asarray(facet_numbers, dtype=np.intc)
    quadrature_permutation = np.asarray(permutation_codes, dtype=np.uint8)
    facet_tensor = kernel(coordinate_dofs, entity_local_index, quadrature_permutation)
    facet_tensors[plus, minus] = facet_tensor
    print("Interior facet tensor", (plus, minus), facet_tensor)

    blocks = [
        [
            facet_block_kernels[plus_key, minus_key, row, col](
                coordinate_dofs, entity_local_index, quadrature_permutation
            )
            for col in range(2)
        ]
        for row in range(2)
    ]
    np.testing.assert_allclose(np.block(blocks), facet_tensor, atol=1e-6, rtol=1e-6)

    # The continuous field has zero jump on both interfaces.
    facet_x = np.concatenate((x_dofs[plus], x_dofs[minus]))
    facet_energy = facet_x @ facet_tensor @ facet_x
    np.testing.assert_allclose(facet_energy, 0.0, atol=1e-6)
    patch_energy += facet_energy

    # A unit jump costs 10 * h_facet / h_length. Both rules give the same facet length here.
    unit_jump = np.concatenate((np.ones_like(x_dofs[plus]), np.zeros_like(x_dofs[minus])))
    penalty_energy = unit_jump @ facet_tensor @ unit_jump
    np.testing.assert_allclose(penalty_energy, 10.0, rtol=1e-6)

# The squared gradient is one. Bending the interior facet transfers area between its neighbours.
# The exterior facet adds the area under 4 * boundary_offset * s * (1 - s) for s between 0 and 1.
expected_area = 2.0 + 2.0 * boundary_offset / 3.0
np.testing.assert_allclose(patch_energy, expected_area, rtol=1e-6)
print("Patch energy for u(x, y) = x", patch_energy)

# %% [markdown]
# ## Plus and minus fields as a pair
#
# On the curved interface, use a separate one-cell space on each side.
# Each test or trial argument is a pair ordered (triangle, quadrilateral).
# Supplying zero for one member selects the other member's DOFs.

# %%
cells, facet_numbers, permutation_codes = interior_facets[1]
plus_cell, minus_cell = cells
plus_facet, minus_facet = facet_numbers
plus_permutation, minus_permutation = permutation_codes

V_plus = cell_spaces[elements_by_cell[plus_cell]]
V_minus = cell_spaces[elements_by_cell[minus_cell]]
plus_entry = subentity(
    V_plus.domain[0], dimension=1, local_entity=plus_facet, permutation=plus_permutation
)
minus_entry = subentity(
    V_minus.domain[0], dimension=1, local_entity=minus_facet, permutation=minus_permutation
)

# %% [markdown]
# Bind one pair for the test axis and one for the trial axis.

# %%
v_plus = function(V_plus, "v_plus")
v_minus = function(V_minus, "v_minus")
test = (v_plus, v_minus)

u_plus = function(V_plus, "u_plus")
u_minus = function(V_minus, "u_minus")
trial = (u_plus, u_minus)

facet_integral = sipg_facet_integral(test, trial, plus_entry, minus_entry, facet_numbers)
a = form(facet_integral, (test, trial))

# %% [markdown]
# Select the triangle test rows and the quadrilateral trial columns.

# %%
zero = num(0)
plus_test = (v_plus, zero)
minus_trial = (zero, u_minus)
selected = apply(a, (plus_test, minus_trial))

selected_ref = lower(selected)
selected_sum = apply_quadrature(selected_ref, *facet_rule)
block = form(selected_sum, (v_plus, u_minus))

# %% [markdown]
# Evaluate the block on the curved interface and compare it with the full tensor.

# %%
x_plus = V_plus.domain.coordinate_function
x_minus = V_minus.domain.coordinate_function
evaluate_block = trace(block, x_plus, x_minus)

coords_plus = nodes[geometry_dofmaps[plus_cell]]
coords_minus = nodes[geometry_dofmaps[minus_cell]]
A_pm = evaluate_block(coords_plus, coords_minus)

# The first three DOFs belong to the triangle and the last four to the quadrilateral.
full_tensor = facet_tensors[cells]
expected_block = full_tensor[:3, 3:]
np.testing.assert_allclose(A_pm, expected_block, atol=1e-6, rtol=1e-6)
