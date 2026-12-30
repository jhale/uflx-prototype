# SPDX-License-Identifier: MIT
"""Test the elasticity basis and the generated C for a symmetric tensor."""

import basix
import numpy as np
import pytest

from examples.unfinished.tensor_symmetries import elasticity
from uflx.calculus import gradient, integral
from uflx.forms import form, function, tensor_product, value_space
from uflx.geometry import coordinate_chart
from uflx.optimisation import lower_optimised
from uflx.tensors import index, index_sum, tensor
from uflx_basix.cells import cell as reference_cell
from uflx_basix.spaces import function_space
from uflx_extensions.literals import array, table
from uflx_extensions.quadrature import apply_quadrature
from uflx_extensions.symmetry import symmetry_basis


def test_elasticity_basis():
    import jax
    from uflx_jax_compiler.interpreter import trace

    B = symmetry_basis((3,) * 4, elasticity)
    assert B.shape == (21, 3, 3, 3, 3)
    assert np.count_nonzero(B) == 81
    # Six unordered index pairs in lower-triangle order, then their symmetric square.
    i, j = np.tril_indices(3)
    pairs = np.empty((3, 3), dtype=int)
    pairs[i, j] = pairs[j, i] = np.arange(6)
    r, s = np.tril_indices(6)
    slots = np.empty((6, 6), dtype=int)
    slots[r, s] = slots[s, r] = np.arange(21)
    expected = slots[pairs[:, :, None, None], pairs]
    c = function(value_space((21,)), "c")
    with jax.enable_x64(True):
        for representation in (table, array):
            a = index("a")
            C = index_sum(c[a] * representation(B)[a], a)
            np.testing.assert_array_equal(trace(C, c)(np.arange(21.0)), expected)


@pytest.mark.parametrize("degree", [1, 2])
def test_elasticity_c(degree):
    """Compare generated C with a direct gather using the experimental FFCx."""
    ffcx = pytest.importorskip("ffcx")
    if not hasattr(ffcx, "compile_c"):
        pytest.skip("requires the UFLx version of FFCx")
    from uflx_basix.discretisation import discretise_blocks, dofs

    cell = basix.CellType.tetrahedron

    def element(d):
        return basix.create_element(basix.ElementFamily.P, cell, d, discontinuous=(d == 0))

    E = value_space((3,))
    X = tensor_product(function_space(reference_cell(cell), element(1)), E)
    mesh = coordinate_chart(function(X, "x"))
    V = tensor_product(function_space(mesh, element(degree)), E)
    Q = tensor_product(function_space(mesh, element(degree - 1)), value_space((21,)))
    c = function(Q, "c")
    v, u = (function(V, name) for name in "vu")
    G, H = gradient(v, mesh), gradient(u, mesh)
    axes = tuple(map(index, "ijkl"))
    i, j, k, l = axes
    rule = basix.make_quadrature(cell, 2 * degree - 1)

    def source(C):
        work = index_sum(G[i, j] * C[axes] * H[k, l], *axes)
        expr = lower_optimised(integral(work, mesh))
        sampled = form(apply_quadrature(expr, *rule), v, u)
        (value,) = discretise_blocks(sampled).values()
        return ffcx.compile_c(form(value, dofs(mesh.expression), dofs(c)))

    def gather(positions):
        if positions.ndim == 0:
            return c[int(positions)]
        return tensor(tuple(gather(row) for row in positions))

    B = symmetry_basis((3,) * 4, elasticity)
    direct = source(gather(B.argmax(axis=0)))
    for representation in (array, table):
        a = index("a")
        C = index_sum(c[a] * representation(B)[a], a)
        assert source(C) == direct
