# Copyright (C) 2026 Jack S. Hale
#
# SPDX-License-Identifier: MIT

"""Jacobi and additive Schwarz from a physical finite element energy.

Each cell basis map B_K gathers the free coefficients and reconstructs
a Basix field. Differentiating the sum of E_K(B_K x) gives a global
residual and Hessian action without forming a global stiffness matrix.

The columns of each injection P are directions in the global space.
Testing in these directions applies the adjoint P^T to the residual.
Only the small restricted Hessian is tabulated. All arithmetic in the
update, including the sum over patches, belongs to the UFLx expression.
"""

import basix
import numpy as np

from uflx.arithmetic import num
from uflx.calculus import directional_derivative, gradient, integral
from uflx.forms import apply, form, function
from uflx.geometry import create_mesh, euclidean_space, push_forward
from uflx.passes import apply_derivatives, lower
from uflx.tensors import component, component_tensor, index, index_sum, inverse, tensor, transpose
from uflx_basix.basis import BasixBasis
from uflx_basix.cells import create_topology
from uflx_basix.spaces import function_space
from uflx_extensions.literals import table
from uflx_extensions.quadrature import apply_quadrature
from uflx_jax_compiler.interpreter import trace


def variations(energy, x):
    """Return the negative first variation and the Hessian as forms."""
    v, u = (function(x.space, ("variation", energy, x, name)) for name in ("v", "u"))
    first = apply_derivatives(directional_derivative(energy, x, v))
    second = apply_derivatives(directional_derivative(first, x, u))
    return form(-first, (v,)), form(second, (v, u))


def assemble_vector(r, basis):
    """Tabulate a global functional on the rows of a coefficient basis."""
    i = index("row")
    return component_tensor(apply(r, (component(basis, (i,)),)), (i,))


def correction(r, a, directions):
    """Use one direction per patch (m, n) or a row basis per patch (m, k, n).

    Assume independent directions and positive definite restricted Hessians.
    Explicit inversion here is only intended for tiny blocks.
    """
    patch, i, j = (index(name) for name in ("patch", "i", "j"))
    rows = component(directions, (patch,))
    if len(rows.value_shape) == 1:
        # Scalar solve. The same direction fills both Hessian slots.
        p = rows
        update = (apply(r, (p,)) / apply(a, (p, p))) * p
    else:
        p, q = component(rows, (i,)), component(rows, (j,))
        rhs = assemble_vector(r, rows)
        block = component_tensor(apply(a, (p, q)), (i, j))
        update = transpose(rows) @ (inverse(block) @ rhs)
    return index_sum(update, (patch,))


def basis_map(C, V, dofs):
    """Map global coefficients to a scalar field on one physical cell.

    The caller supplies local DOFs in Basix order. A shared global index
    enforces continuity and None prescribes a homogeneous boundary value.
    """
    c = function(C, "c")
    local = tensor(tuple(num(0) if d is None else c[d] for d in dofs))
    phi = BasixBasis(V.reference_space, 0)
    return form(push_forward(local @ phi, V.domain, V.law), (c,))


def assemble_energy(x, cells, rule):
    """Pull each cell functional back along its basis map, then sum.

    Differentiating this sum applies the dual maps to the cell residuals.
    Shared entries therefore accumulate before any division in correction().
    The mesh is unrolled here to keep the experiment entirely symbolic.
    """
    energy = num(0)
    for functional, B in cells:
        cell_energy = apply(functional, (apply(B, (x,)),))
        energy = energy + apply_quadrature(lower(cell_energy), *rule)
    return energy


def poisson_energy(x, vertices, dofmap, degree=1):
    """Poisson energy on affine intervals with unit source."""
    cell = basix.CellType.interval
    topology = create_topology(cell)
    p1 = basix.create_element(basix.ElementFamily.P, cell, 1)
    geometry_basis = BasixBasis(function_space(topology, p1), 0)
    element = basix.create_element(basix.ElementFamily.P, cell, degree)
    cells = []
    for left, right, dofs in zip(vertices[:-1], vertices[1:], dofmap, strict=True):
        coordinates = table([[left, right]]) @ geometry_basis
        mesh = create_mesh(coordinates, euclidean_space((1,)))
        V = function_space(mesh, element)
        w = function(V, "w")
        g = gradient(w, mesh)
        functional = form(integral((g @ g) / num(2) - w, mesh), (w,))
        cells.append((functional, basis_map(x.space, V, dofs)))
    return assemble_energy(x, cells, basix.make_quadrature(cell, 2 * degree))


if __name__ == "__main__":
    V = euclidean_space((3,))
    x = function(V, "x")
    dofmap = ((None, 0), (0, 1), (1, 2), (2, None))
    r, a = variations(poisson_energy(x, (0, 1, 3, 4, 7), dofmap), x)
    phi = V.basis
    for name, directions in (
        ("Jacobi", phi),
        ("Overlapping patches", tensor((tensor((phi[0], phi[1])), tensor((phi[1], phi[2]))))),
    ):
        step = x + num(2 / 3) * correction(r, a, directions)
        print(name, trace(step, x)(np.zeros(3)))
