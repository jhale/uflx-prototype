# Copyright (C) 2026 Jack S. Hale
#
# SPDX-License-Identifier: MIT

"""Matrix-free Jacobi and additive Schwarz from the same Poisson energy."""

import basix
import numpy as np

from uflx.arithmetic import num
from uflx.calculus import directional_derivative as D
from uflx.calculus import gradient, integral
from uflx.forms import function
from uflx.geometry import create_mesh, euclidean_space, push_forward
from uflx.passes import apply_derivatives, lower
from uflx.tensors import component_tensor, index, index_sum, inverse, tensor, transpose
from uflx_basix.basis import BasixBasis
from uflx_basix.cells import create_topology
from uflx_basix.spaces import function_space
from uflx_extensions.literals import table
from uflx_extensions.quadrature import apply_quadrature
from uflx_jax_compiler.interpreter import trace


def poisson_energy(x, vertices, dofmap, degree=1):
    """Sum physical cell energies. Shared indices accumulate before division."""
    cell = basix.CellType.interval
    topology = create_topology(cell)
    P = basix.ElementFamily.P
    p1 = basix.create_element(P, cell, 1)
    geometry = BasixBasis(function_space(topology, p1), 0)
    element = basix.create_element(P, cell, degree)
    rule = basix.make_quadrature(cell, 2 * degree)

    energy = num(0)
    for left, right, dofs in zip(vertices[:-1], vertices[1:], dofmap, strict=True):
        mesh = create_mesh(table([[left, right]]) @ geometry, euclidean_space((1,)))
        V = function_space(mesh, element)
        # Reconstruct the field in Basix order. None fixes an endpoint to zero.
        local = tensor(tuple(num(0) if d is None else x[d] for d in dofs))
        w = push_forward(local @ BasixBasis(V.reference_space, 0), mesh, V.law)
        g = gradient(w, mesh)
        cell_energy = integral((g @ g) / num(2) - w, mesh)
        energy = energy + apply_quadrature(lower(cell_energy), *rule)
    return energy


def jacobi(E, x):
    """Differentiate twice in the same coordinate direction for the diagonal."""
    i = index("i")
    p = x.space.basis[i]
    g = D(E, x, p)
    return apply_derivatives(component_tensor(-g / D(g, x, p), (i,)))


def schwarz(E, x, patches):
    """Solve a small Hessian block per patch and add the corrections."""
    k, i, j = index("k"), index("i"), index("j")
    R = patches[k]
    g = D(E, x, R[i])
    rhs = component_tensor(-g, (i,))
    block = component_tensor(D(g, x, R[j]), (i, j))
    return apply_derivatives(index_sum(transpose(R) @ (inverse(block) @ rhs), (k,)))


if __name__ == "__main__":
    x = function(euclidean_space((3,)), "x")
    dofmap = ((None, 0), (0, 1), (1, 2), (2, None))
    E = poisson_energy(x, (0, 1, 3, 4, 7), dofmap)
    patches = table(np.eye(3)[[[0, 1], [1, 2]]])
    for name, delta in (("Jacobi", jacobi(E, x)), ("Schwarz", schwarz(E, x, patches))):
        step = x + num(2 / 3) * delta
        print(name, trace(step, x)(np.zeros(3)))
