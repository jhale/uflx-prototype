# Copyright (C) 2026 Jack S. Hale
#
# SPDX-License-Identifier: MIT

"""Jacobi and additive Schwarz from one energy in real coefficient space.

The columns of each injection P are directions in the global space.
Testing in these directions applies the adjoint P^T to the residual.
Only the small restricted Hessian is tabulated. All arithmetic in the
update, including the sum over patches, belongs to the UFLx expression.
"""

import numpy as np

from uflx.arithmetic import num
from uflx.calculus import directional_derivative
from uflx.forms import apply, form, function
from uflx.geometry import euclidean_space
from uflx.passes import apply_derivatives
from uflx.tensors import component, component_tensor, index, index_sum, inverse, tensor, transpose
from uflx_jax_compiler.interpreter import trace


def variations(energy, x):
    """Return the negative first variation and the Hessian as forms."""
    v, u = (function(x.space, ("variation", energy, x, name)) for name in ("v", "u"))
    first = apply_derivatives(directional_derivative(energy, x, v))
    second = apply_derivatives(directional_derivative(first, x, u))
    return form(-first, (v,)), form(second, (v, u))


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
        rhs = component_tensor(apply(r, (p,)), (i,))
        block = component_tensor(apply(a, (p, q)), (i, j))
        update = transpose(rows) @ (inverse(block) @ rhs)
    return index_sum(update, (patch,))


def poisson_energy(x, lengths):
    """Exact P1 energy for -u'' = 1 with zero endpoint values."""
    values = (num(0), *(x[i] for i in range(len(lengths) - 1)), num(0))
    energy = num(0)
    for left, right, h in zip(values[:-1], values[1:], lengths, strict=True):
        jump = right - left
        energy = energy + (jump * jump / num(h) - num(h) * (left + right)) / num(2)
    return energy


if __name__ == "__main__":
    V = euclidean_space((3,))
    x = function(V, "x")
    r, a = variations(poisson_energy(x, (1, 2, 1, 3)), x)
    phi = V.basis
    for name, directions in (
        ("Jacobi", phi),
        ("Overlapping patches", tensor((tensor((phi[0], phi[1])), tensor((phi[1], phi[2]))))),
    ):
        step = x + num(2 / 3) * correction(r, a, directions)
        print(name, trace(step, x)(np.zeros(3)))
