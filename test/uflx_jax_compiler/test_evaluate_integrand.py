# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

import basix
import jax
import numpy as np
import pytest

from uflx._src.binding.scope import binding_signature
from uflx.algorithms import walk
from uflx.arithmetic import conjugate, num, real_part
from uflx.calculus import coordinate, gradient, integral
from uflx.forms import form, function, tensor_product, value_space
from uflx.geometry import domain_map, pull_back
from uflx.nodes import IndexSum
from uflx.optimisation import optimise, simplify
from uflx.passes import lower
from uflx.tensors import index, index_sum, tensor
from uflx_basix.cells import create_topology
from uflx_basix.evaluation import evaluate_integrand, evaluate_reference_field
from uflx_basix.spaces import function_space
from uflx_basix.tabulation import basis_table_requests
from uflx_extensions.quadrature import apply_quadrature, weighted_sum
from uflx_extensions.runtime_arrays import RuntimeArray, runtime_array, runtime_extent
from uflx_jax_compiler.interpreter import trace

from .components import symmetric


def test_local_samples_share_native_values_and_mixed_partials():
    T = create_topology(basix.CellType.triangle)
    (K,) = T.cell_types
    p2 = basix.create_element(basix.ElementFamily.P, K.cell_type, 2)
    (V,) = function_space(T, p2)
    u, v = (function(V, name) for name in ("u", "v"))
    hessian = gradient(gradient(u, K), K)
    a = form(integral(v * (u + hessian[0, 1]) * coordinate(K)[0], K), (v, u))
    n, q = runtime_extent("n"), index("q")
    points, weights = (
        runtime_array("points", (n, 2), dtype=np.float64),
        runtime_array("weights", (n,), dtype=np.float64),
    )
    samples, tables = evaluate_integrand(a, points, q)
    assert set(tables) == {(p2, 2)}
    basis = tables[p2, 2]
    assert isinstance(basis, RuntimeArray) and basis.value_shape == (6, n, p2.dim, 1)
    assert samples.value_shape == (p2.dim, p2.dim) and samples.free_indices == ((q, n),)
    evaluate = jax.jit(trace(samples, points, basis))
    assemble = jax.jit(trace(weighted_sum(samples, weights, q), points, weights, basis))

    rng = np.random.default_rng(2026)
    for count in (0, 1, 4):
        pts = rng.uniform(0, 0.5, (count, 2))
        w = rng.normal(size=count)
        rows = rng.normal(size=(6, count, p2.dim, 1))
        values = rows[0, :, :, 0]
        trial = values + rows[basix.index(1, 1), :, :, 0]
        expected = np.einsum("q,qi,qj->qij", pts[:, 0], values, trial)
        np.testing.assert_allclose(evaluate(pts, rows), expected, atol=1e-13)
        np.testing.assert_allclose(
            assemble(pts, w, rows), np.einsum("q,qij->ij", w, expected), atol=1e-13
        )


@pytest.mark.parametrize("order", [0, 1])
def test_product_contraction_keeps_native_dofs_and_components_separate(order):
    T = create_topology(basix.CellType.triangle)
    (K,) = T.cell_types
    p2 = basix.create_element(basix.ElementFamily.P, K.cell_type, 2)
    V = tensor_product(function_space(T, p2)[0], value_space((3,)))
    v, u = function(V, "v"), function(V, "u")
    i, j = index("i"), index("j")
    body = index_sum(gradient(v, K)[i, j] * gradient(u, K)[i, j], (i, j)) if order else v @ u
    points, _ = basix.make_quadrature(K.cell_type, 2)
    bilinear = form(integral(body, K), (v, u))
    samples, tables = evaluate_integrand(bilinear, points, index("q"))
    assert samples.value_shape == (p2.dim, 3, p2.dim, 3)
    assert set(tables) == {(p2, order)}
    reduced = simplify(samples)
    # Only the derivative axis, if present, still needs a sum.
    sums = [binding_signature(x) for x in walk(reduced) if isinstance(x, IndexSum)]
    assert sums == ([(2,)] if order else [])
    rows = p2.tabulate(order, points)
    D = rows[order:, ..., 0]
    expected = np.einsum("kqi,kqj,ab->qiajb", D, D, np.eye(3))
    for expr in (samples, reduced):
        values = trace(expr, tables[p2, order])(rows)
        np.testing.assert_allclose(values, expected, atol=1e-13)


def test_product_slot_packs_product_and_vector_elements_and_preserves_value_axes():
    T = create_topology(basix.CellType.triangle)
    (K,) = T.cell_types
    p1 = basix.create_element(basix.ElementFamily.P, K.cell_type, 1)
    rt = basix.create_element(basix.ElementFamily.RT, K.cell_type, 1)
    V = tensor_product(function_space(T, p1, scalar_type="complex")[0], value_space((2,)))
    v = function(V, "v")
    (W,) = function_space(T, rt, scalar_type="complex")
    w = function(W, "w")
    a = form(integral(num(1j) * (v + w), K), ((conjugate(v), w),))
    q = index("q")
    points, _ = basix.make_quadrature(K.cell_type, 2)
    samples, tables = evaluate_integrand(a, points, q)
    assert set(tables) == {(p1, 0), (rt, 0)}
    kernel = trace(samples, tables[p1, 0], tables[rt, 0])
    scalar, vector = p1.tabulate(0, points), rt.tabulate(0, points)
    blocks = np.einsum("qi,ab->qiab", scalar[0, :, :, 0], np.eye(2))
    expected = 1j * np.concatenate((blocks.reshape(len(points), 2 * p1.dim, 2), vector[0]), axis=1)
    assert tables[p1, 0].dtype == tables[rt, 0].dtype == np.complex128
    with pytest.raises(TypeError, match="complex128"):
        kernel(scalar, vector)
    result = jax.jit(kernel)(scalar.astype(np.complex128), vector.astype(np.complex128))
    np.testing.assert_allclose(result, expected, atol=1e-13)


def test_symmetric_argument_basis_has_two_off_diagonal_entries():
    T = create_topology(basix.CellType.triangle)
    (K,) = T.cell_types
    p1 = basix.create_element(basix.ElementFamily.P, K.cell_type, 1)
    V = tensor_product(function_space(K, p1), value_space((3,)))
    v = function(V, "v")
    load = integral(symmetric(v), K)
    points = np.array([[0.2, 0.3]])
    rows = p1.tabulate(0, points)
    blocks = np.array([[[1, 0], [0, 0]], [[0, 1], [1, 0]], [[0, 0], [0, 1]]])
    expected = np.einsum("a,bij->abij", rows[0, 0, :, 0], blocks).reshape(p1.dim * 3, 2, 2)

    discrete = form(apply_quadrature(load, points, [1.0]), (v,))
    np.testing.assert_allclose(trace(discrete)(), expected)

    samples, tables = evaluate_integrand(form(load, (v,)), points, index("q"))
    assert samples.value_shape == (p1.dim, 3, 2, 2)
    values = trace(samples, tables[p1, 0])(rows)[0]
    np.testing.assert_allclose(values.reshape(expected.shape), expected)


@pytest.mark.parametrize("order", [0, 1])
def test_symmetric_basis_contraction_counts_both_shear_entries(order):
    T = create_topology(basix.CellType.triangle)
    (K,) = T.cell_types
    p1 = basix.create_element(basix.ElementFamily.P, K.cell_type, 1)
    V = tensor_product(function_space(K, p1), value_space((3,)))
    v, u = function(V, "v"), function(V, "u")
    axes = tuple(map(index, "ijk" if order else "ij"))
    a, b = symmetric(v), symmetric(u)
    if order:
        a, b = lower(gradient(a, K)), lower(gradient(b, K))
    body = index_sum(a[axes] * b[axes], axes)
    points = np.array([[0.2, 0.3]])
    bilinear = form(integral(body, K), (v, u))
    samples, tables = evaluate_integrand(bilinear, points, index("q"))
    rows = p1.tabulate(order, points)
    D = rows[order:, ..., 0]
    expected = np.einsum("kqi,kqj,ab->qiajb", D, D, np.diag([1, 2, 1]))
    reduced = optimise(samples)
    for expr in (samples, reduced):
        values = trace(expr, tables[p1, order])(rows)
        np.testing.assert_allclose(values.reshape(expected.shape), expected, atol=1e-13)


def test_single_precision_real_and_complex_arguments_share_a_basis_table():
    T = create_topology(basix.CellType.interval)
    (K,) = T.cell_types
    p1 = basix.create_element(basix.ElementFamily.P, K.cell_type, 1, dtype=np.float32)
    V = tensor_product(function_space(T, p1, scalar_type="complex")[0], value_space((2, 2)))
    v = function(V, "v")
    (W,) = function_space(T, p1)
    w = function(W, "w")
    a = form(integral(real_part(v[0, 0]) * w, K), (v, w))
    points = np.array([[0.25], [0.75]], dtype=np.float32)
    samples, tables = evaluate_integrand(a, points, index("q"))
    assert set(tables) == {(p1, 0)}
    basis = tables[p1, 0]
    assert basis.dtype == np.complex64
    rows = p1.tabulate(0, points)
    result = jax.jit(trace(samples, basis))(rows.astype(basis.dtype))
    expected = np.zeros((len(points), p1.dim, 4, p1.dim), dtype=np.float32)
    values = rows[0, :, :, 0]
    expected[:, :, 0, :] = values[:, :, None] * values[:, None, :]
    assert result.dtype == expected.dtype
    np.testing.assert_allclose(result, expected)


def test_sample_topology_slot_and_unused_argument():
    T = create_topology(basix.CellType.interval, basix.CellType.interval)
    K = T.cell_types[1]
    p1, p2 = (basix.create_element(basix.ElementFamily.P, K.cell_type, d) for d in (1, 2))
    v = function(function_space(T, p1, p2), "v")
    unused = function(function_space(T, p1, p1)[0], "unused")
    a = form(integral(pull_back(v, T[1]), K), (unused, v))
    pts = np.array([[0.2], [0.6]])
    samples, tables = evaluate_integrand(a, pts, index("q"))
    assert set(tables) == {(p2, 0)}
    rows = p2.tabulate(0, pts)
    result = trace(samples, tables[p2, 0])(rows)
    expected = np.zeros((len(pts), p1.dim, p1.dim + p2.dim))
    expected[:, :, p1.dim :] = rows[0, :, None, :, 0]
    np.testing.assert_allclose(result, expected)


def test_sampling_boundary_and_distinct_point_operands():
    T = create_topology(basix.CellType.interval)
    (K,) = T.cell_types
    p1 = basix.create_element(basix.ElementFamily.P, K.cell_type, 1)
    (U,) = function_space(T, p1)
    u = function(U, "u")
    q, n = index("q"), runtime_extent("n")
    pts = runtime_array("points", (n, 1), dtype=np.float64)
    load = integral(u, K)
    with pytest.raises(TypeError, match="Form"):
        evaluate_integrand(load, pts, q)
    shifted = pull_back(u, domain_map(K, coordinate(K) * num(0.5), K))
    with pytest.raises(ValueError, match="sampling point"):
        evaluate_integrand(form(integral(u + shifted, K), (u,)), pts, q)
    a = form(load, (u,))
    tables = evaluate_integrand(a, pts, q)[1]
    assert tables == evaluate_integrand(a, pts, index("s"))[1]
    assert (
        tables
        != evaluate_integrand(a, runtime_array("other points", (n, 1), dtype=np.float64), q)[1]
    )


def test_sampling_index_is_free_across_an_integrand_binder():
    T = create_topology(basix.CellType.interval)
    (K,) = T.cell_types
    p1 = basix.create_element(basix.ElementFamily.P, K.cell_type, 1)
    (V,) = function_space(T, p1)
    v = function(V, "v")
    q = index("q")
    a = form(integral(index_sum(tensor((v, v))[q], (q,)), K), (v,))
    points = np.array([[0.1], [0.4], [0.7]])
    samples, tables = evaluate_integrand(a, points, q)
    rows = p1.tabulate(0, points)
    assert samples.free_indices == ((q, len(points)),)
    np.testing.assert_allclose(trace(samples, tables[p1, 0])(rows), 2 * rows[0, :, :, 0])


def test_empty_reference_gradient_uses_no_table():
    T = create_topology(basix.CellType.point)
    (K,) = T.cell_types
    p0 = basix.create_element(basix.ElementFamily.P, K.cell_type, 0)
    (V,) = function_space(T, p0)
    v = function(V, "v")
    samples, tables = evaluate_integrand(
        form(integral(gradient(v, K), K), (v,)), np.empty((3, 0)), index("q")
    )
    assert tables == {}
    assert trace(samples)().shape == (3, 1, 0)


def test_sum_factorised_rt_dg_samples_with_runtime_factor_tables():
    triangle, interval = basix.CellType.triangle, basix.CellType.interval
    rt = basix.create_element(basix.ElementFamily.RT, triangle, 1)
    dg = basix.create_element(basix.ElementFamily.P, interval, 1, discontinuous=True)
    V = function_space(create_topology(triangle), rt)
    W = function_space(create_topology(interval), dg)
    S = tensor_product(V, W)
    C = runtime_array("C", (rt.dim, dg.dim), dtype=np.float64)
    X = runtime_array("X", (runtime_extent("nx"), 2), dtype=np.float64)
    Z = runtime_array("Z", (runtime_extent("nz"), 1), dtype=np.float64)
    values = evaluate_reference_field(S, C, (X, Z))
    assert values.value_shape == (X.value_shape[0], Z.value_shape[0], 2)
    requests = {r.point_source: r for r in basis_table_requests(values)}
    assert {(p, r.element, r.order) for p, r in requests.items()} == {(X, rt, 0), (Z, dg, 0)}
    evaluate = jax.jit(trace(values, C, X, Z, requests[X], requests[Z]))
    x = np.array([[0.2, 0.3], [0.4, 0.1]])
    z = np.array([[0.1], [0.55], [0.9]])
    c = np.arange(6.0).reshape(3, 2) - 0.7
    a, b = rt.tabulate(0, x), dg.tabulate(0, z)
    # Alter the supplied tables to catch a fallback that silently retabulates at x and z.
    a, b = 2 * a, 3 * b
    expected = np.einsum("aic,bj,ij->abc", a[0], b[0, :, :, 0], c)
    np.testing.assert_allclose(evaluate(c, x, z, a, b), expected, atol=1e-13)


def test_repeated_factors_match_basix_tensor_product_hex():
    args = basix.ElementFamily.P, basix.CellType.hexahedron, 2, basix.LagrangeVariant.equispaced
    ordering = basix.finite_element.tp_dof_ordering(*args)
    assert ordering is not None
    element = basix.create_element(*args, dof_ordering=ordering)
    (factor_elements,) = element.get_tensor_product_representation()
    spaces = [function_space(create_topology(e.cell_type), e) for e in factor_elements]
    z = np.array([[0.13], [0.68]])
    c = np.arange(element.dim, dtype=float).reshape(3, 3, 3)
    values = evaluate_reference_field(tensor_product(*spaces), c, (z, z, z))
    assert len(basis_table_requests(values)) == 1
    grid = np.stack(np.meshgrid(z[:, 0], z[:, 0], z[:, 0], indexing="ij"), axis=-1)
    native = element.tabulate(0, grid.reshape(-1, 3))[0, :, :, 0] @ c.ravel()
    np.testing.assert_allclose(trace(values)(), native.reshape(2, 2, 2), atol=1e-13)


@pytest.mark.parametrize("order", [0, 1])
def test_packed_matrix_matches_native_integrand(order):
    from uflx_extensions.literals import table
    from uflx_extensions.symmetry import symmetry_basis

    T = create_topology(basix.CellType.triangle)
    (K,) = T.cell_types
    element = basix.create_element(basix.ElementFamily.P, K.cell_type, 1)
    P = function_space(T, element)
    V = tensor_product(P[0], value_space((3,)))
    # Independent P1 oracle: three matrix basis functions at each vertex.
    basis = np.eye(3)[:, [0, 1, 1, 2]]
    dual = np.eye(4)[[0, 2, 3]]
    weights = [[np.kron(m, dual[:, :, None, None]) for m in row] for row in element.M]
    native = basix.create_custom_element(
        K.cell_type,
        (2, 2),
        np.einsum("ab,ij->aijb", element.wcoeffs, basis, order="C").reshape(9, 12),
        element.x,
        weights,
        0,
        element.map_type,
        element.sobolev_space,
        False,
        -1,
        1,
        element.polyset_type,
    )
    S = function_space(K, native)

    def body(A, B):
        if order:
            A, B = gradient(A, K), gradient(B, K)
        axes = tuple(map(index, "ijk" if order else "ij"))
        return integral(index_sum(A[axes] * B[axes], axes), K)

    def compiled(f):
        points = np.array([[0.2, 0.3]])
        samples, tables = evaluate_integrand(lower(f), points, index("q"))
        (((e, n), table_input),) = tables.items()
        return trace(optimise(samples), table_input)(e.tabulate(n, points)).reshape(9, 9)

    u, v = function(V, "u"), function(V, "v")
    a = index("a")
    B = table(symmetry_basis((2, 2), [((1, 0), 1)]))
    packed = form(body(index_sum(u[a] * B[a], (a,)), index_sum(v[a] * B[a], (a,))), (u, v))
    assert packed.argument_spaces == (V, V)
    np.testing.assert_allclose(compiled(packed), compiled(form((S, S), body)), atol=1e-13)


def test_product_argument_gradient_uses_selected_basis_row():
    triangle = basix.CellType.triangle
    T = create_topology(triangle)
    (K,) = T.cell_types
    p2 = basix.create_element(basix.ElementFamily.P, triangle, 2)
    V = tensor_product(function_space(T, p2)[0], value_space((3,)))
    u = function(V, "u")
    points = np.array([[0.2, 0.3]])
    load = integral(gradient(u, K), K)
    sampled = form(apply_quadrature(load, points, [1.0]), (u,))
    rows = p2.tabulate(1, points)[1:, 0, :, 0]
    expected = np.einsum("di,ab->iabd", rows, np.eye(3)).reshape(-1, 3, 2)
    np.testing.assert_allclose(trace(sampled)(), expected, atol=1e-13)
