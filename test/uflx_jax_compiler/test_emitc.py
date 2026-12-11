"""Compile and run generated C kernels."""

import ctypes
import shutil
import subprocess
from itertools import permutations
from pathlib import Path

import basix
import jax
import numpy as np
import pytest
from jax.interpreters.mlir import make_ir_context
from jaxlib.mlir import ir

from uflx.arithmetic import num
from uflx.calculus import gradient, integral
from uflx.forms import form, function
from uflx.geometry import create_mesh, euclidean_space, push_forward
from uflx.passes import lower
from uflx.tensors import index, index_sum
from uflx_basix.cells import create_topology
from uflx_basix.spaces import function_space, tensor_product
from uflx_extensions.quadrature import apply_quadrature
from uflx_jax_compiler import _mlir
from uflx_jax_compiler._mlir.tools import require_mlir_tools
from uflx_jax_compiler.emitc import generate_c, lowering_stages
from uflx_jax_compiler.interpreter import trace
from uflx_jax_compiler.ufcx import compile_ufcx_cell, emit_ufcx_tabulate_tensor


@pytest.fixture(scope="module", autouse=True)
def require_emitc_tools():
    if not all(shutil.which(tool) for tool in ("clang-format", "cc")):
        pytest.skip("requires clang-format and a C compiler")
    try:
        require_mlir_tools("mlir-opt", "mlir-translate")
    except (FileNotFoundError, RuntimeError) as error:
        pytest.skip(str(error))


def compile_kernel(source, name, tmp_path):
    library = tmp_path / f"{name}.so"
    subprocess.run(
        ["cc", "-std=c99", "-pedantic-errors", "-shared", "-fPIC", "-x", "c", "-", "-o", library],
        input=source,
        text=True,
        check=True,
    )
    return getattr(ctypes.CDLL(str(library)), name)


def test_p1_tetrahedron(tmp_path):
    cell = basix.CellType.tetrahedron
    T = create_topology(cell)
    p1 = basix.create_element(basix.ElementFamily.P, cell, 1)
    V = function_space(T, p1)
    x = function(tensor_product(function_space(T, p1), euclidean_space((3,))), "x")
    mesh = create_mesh(x, euclidean_space((3,)))
    u, v = function(V, "u"), function(V, "v")
    gu, gv = (gradient(push_forward(f, mesh, V.law), mesh) for f in (u, v))
    a = lower(integral(gv @ gu, mesh))
    form_a = form(apply_quadrature(a, *basix.make_quadrature(cell, 0)), (v, u))
    kernel = jax.jit(trace(form_a, x))

    vertices = np.array([[0.2, 0, 0.3], [1.3, 0.1, 0], [0, 1.2, 0.1], [0.1, 0.2, 1.1]])
    stages = dict(lowering_stages(jax.export.export(kernel)(vertices), "stiffness"))
    assert stages["loops.mlir"].count("arith.divf") == 1
    stiffness = compile_kernel(stages["stiffness.c"], "stiffness", tmp_path)
    stiffness.argtypes = [
        np.ctypeslib.ndpointer(dtype=np.float64, shape=shape, flags="C_CONTIGUOUS")
        for shape in ((4, 3), (4, 4))
    ]
    stiffness.restype = None
    result = np.empty((4, 4))
    for coords in (vertices, vertices[[0, 2, 1, 3]]):
        stiffness(coords, result)
        edges = (coords[1:] - coords[0]).T
        gradients = np.vstack((-np.ones(3), np.eye(3))) @ np.linalg.inv(edges)
        expected = abs(np.linalg.det(edges)) / 6 * (gradients @ gradients.T)
        np.testing.assert_allclose(result, expected, atol=1e-13)


def test_p1_triangle_matrix_lowering(tmp_path):
    cell = basix.CellType.triangle
    topology = create_topology(cell)
    p1 = basix.create_element(basix.ElementFamily.P, cell, 1)
    x = function(tensor_product(function_space(topology, p1), euclidean_space((2,))), "x")
    mesh = create_mesh(x, euclidean_space((2,)))
    V = function_space(mesh, p1)
    v, u = function(V, "v"), function(V, "u")
    rule = basix.make_quadrature(cell, 0)
    a = apply_quadrature(lower(integral(gradient(v, mesh) @ gradient(u, mesh), mesh)), *rule)
    kernel = jax.jit(trace(form(a, (v, u)), x))
    vertices = np.array([[0.2, 0.1], [1.3, 0.4], [-0.3, 1.2]])
    stages = dict(lowering_stages(jax.export.export(kernel)(vertices), "stiffness"))

    # LLVM's standalone tool can register the IRDL dialect. Print StableHLO
    # in generic syntax because that tool does not include StableHLO.
    with make_ir_context() as context:
        context.allow_unregistered_dialects = True
        module = ir.Module.parse(stages["uflx.mlir"])
        generic = module.operation.get_asm(print_generic_op_form=True)
    dialect = Path(_mlir.__file__).with_name("matrix.mlir")
    subprocess.run(
        ["mlir-opt", f"--irdl-file={dialect}", "--allow-unregistered-dialect"],
        input=generic,
        text=True,
        stdout=subprocess.DEVNULL,
        check=True,
    )
    for op in ("uflx.inverse", "uflx.det"):
        assert f'"{op}"' in stages["uflx.mlir"]
        assert f'"{op}"' not in stages["linalg.mlir"]
    assert stages["loops.mlir"].count("arith.divf") == 1

    loops = stages["loops.mlir"]
    # The basis-table contraction may accumulate J in one 2x2 buffer.
    assert loops.count("memref.alloca() : memref<2x2xf64>") <= 1
    assert "memref.alloca() : memref<2x4xf64>" not in loops
    assert "scf.for" in loops
    stiffness = compile_kernel(stages["stiffness.c"], "stiffness", tmp_path)
    stiffness.argtypes = [np.ctypeslib.ndpointer(np.float64)] * 2
    stiffness.restype = None
    result = np.empty((3, 3))
    reference_gradients = np.array([[-1, -1], [1, 0], [0, 1]])
    for coords in (
        vertices,
        vertices[[0, 2, 1]],
        vertices * 1e100,
        vertices * 1e-100,
        np.array([[0.0, 0.0], [1.0, 1.0], [1.0, 1.0 + 1e-7]]),
    ):
        stiffness(coords, result)
        J = (coords[1:] - coords[0]).T
        G = reference_gradients @ np.linalg.inv(J)
        np.testing.assert_allclose(result, abs(np.linalg.det(J)) / 2 * (G @ G.T), atol=1e-13)


@pytest.mark.parametrize("geometry_degree", [1, 2])
def test_quadrature_weights_scale_the_measure_before_the_samples(tmp_path, geometry_degree):
    from uflx_extensions.runtime_arrays import runtime_array

    cell = basix.CellType.triangle
    topology = create_topology(cell)
    p2 = basix.create_element(basix.ElementFamily.P, cell, 2)
    geometry = basix.create_element(basix.ElementFamily.P, cell, geometry_degree)
    x = function(tensor_product(function_space(topology, geometry), euclidean_space((2,))), "x")
    mesh = create_mesh(x, euclidean_space((2,)))
    v = function(function_space(mesh, p2), "v")
    factor = runtime_array("factor", (), dtype=np.float64)
    points, weights = basix.make_quadrature(cell, 5)
    reference = lower(integral(factor * v, mesh))
    a = form(apply_quadrature(reference, points, weights * 1e-100), (v,))
    kernel = jax.jit(trace(a, x, factor))
    coords = geometry.points.copy()
    if geometry_degree == 2:
        coords[3, 0] += 0.05
    large = np.array(1e250)
    stages = dict(lowering_stages(jax.export.export(kernel)(coords, large), "load"))
    if geometry_degree == 2:
        # The curved density runs once per point, outside the test-basis loop.
        with make_ir_context():
            module = ir.Module.parse(stages["loops.mlir"])
            densities = []

            def collect(op):
                if op.name == "math.absf":
                    densities.append(op)
                return ir.WalkResult.ADVANCE

            module.operation.walk(collect)
            (density,) = densities
            loop = density.parent
            assert loop.name == "scf.for" and loop.parent.name == "func.func"
            assert loop.operands[1].owner.attributes["value"].value == len(points)

    load = compile_kernel(stages["load.c"], "load", tmp_path)
    load.argtypes = [np.ctypeslib.ndpointer(np.float64)] * 3
    load.restype = None
    result = np.empty(6)
    # The Jacobian determinant scales by 1e100. Its product with the large
    # sample overflows before weighting, but the weighted measure is finite.
    load(coords * 1e50, large, result)
    gradients = geometry.tabulate(1, points)[1:, :, :, 0]
    jacobians = np.einsum("ia,rqi->qar", coords, gradients)
    expected = (weights * abs(np.linalg.det(jacobians))) @ p2.tabulate(0, points)[0, :, :, 0]
    np.testing.assert_allclose(kernel(coords * 1e50, large) / large, expected, atol=1e-14)
    runtime = jax.jit(trace(form(reference, (v,)), x, factor, reference))
    dynamic = runtime(coords * 1e50, large, (points, weights * 1e-100))
    np.testing.assert_allclose(dynamic / large, expected, atol=1e-14)
    np.testing.assert_allclose(result / large, expected, atol=1e-14)


@pytest.mark.parametrize("size", [2, 3])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_batched_small_determinant(tmp_path, size, dtype):
    from uflx.tensors import determinant
    from uflx_extensions.runtime_arrays import runtime_array

    matrix = runtime_array("matrix", (size, size), dtype=dtype)
    values = np.random.default_rng(42).standard_normal((6, size, size)).astype(dtype)
    values[0] = 0
    values[1] = np.eye(size)[::-1]
    kernel = jax.jit(jax.vmap(trace(determinant(matrix), matrix)))
    stages = dict(lowering_stages(jax.export.export(kernel)(values), "determinants"))
    assert '"uflx.det"' in stages["uflx.mlir"]
    assert "arith.divf" not in stages["loops.mlir"]
    determinants = compile_kernel(stages["determinants.c"], "determinants", tmp_path)
    determinants.argtypes = [np.ctypeslib.ndpointer(dtype)] * 2
    determinants.restype = None
    result = np.empty(len(values), dtype=dtype)
    determinants(values, result)
    np.testing.assert_allclose(result, np.linalg.det(values), atol=10 * np.finfo(dtype).eps)


def test_standalone_inverse_retains_pivoted_lowering(tmp_path):
    from uflx.tensors import inverse
    from uflx_extensions.runtime_arrays import runtime_array

    matrix = runtime_array("matrix", (2, 2), dtype=np.float64)
    kernel = jax.jit(trace(inverse(matrix), matrix))
    value = np.array([[0.0, 1.0], [1.0, 1.0]])
    stages = dict(lowering_stages(jax.export.export(kernel)(value), "invert"))
    assert '"uflx.inverse"' in stages["uflx.mlir"]
    invert = compile_kernel(stages["invert.c"], "invert", tmp_path)
    invert.argtypes = [np.ctypeslib.ndpointer(np.float64)] * 2
    invert.restype = None
    result = np.empty_like(value)
    for scale in (1e-200, 1e200):
        invert(value * scale, result)
        np.testing.assert_allclose(result * scale, np.linalg.inv(value))


def test_p1_mass_folds_basis_gathers(tmp_path):
    cell = basix.CellType.triangle
    topology = create_topology(cell)
    p1 = basix.create_element(basix.ElementFamily.P, cell, 1)
    x = function(tensor_product(function_space(topology, p1), euclidean_space((2,))), "x")
    mesh = create_mesh(x, euclidean_space((2,)))
    V = function_space(mesh, p1)
    v, u = function(V, "v"), function(V, "u")
    rule = basix.make_quadrature(cell, 2)
    a = form(apply_quadrature(lower(integral(v * u, mesh)), *rule), (v, u))
    vertices = np.array([[0.2, 0.1], [1.3, 0.4], [-0.3, 1.2]])
    exported = jax.export.export(jax.jit(trace(a, x)))(vertices)
    stages = dict(lowering_stages(exported, "mass"))

    loops = stages["loops.mlir"]
    assert "memref<3x3xf64> = dense<" in loops
    assert "memref.alloca() : memref<3x3xf64>" not in loops
    kernel = compile_kernel(stages["mass.c"], "mass", tmp_path)
    kernel.argtypes = [np.ctypeslib.ndpointer(np.float64)] * 2
    kernel.restype = None
    result = np.empty((3, 3))
    for coords in (vertices, vertices[[0, 2, 1]]):
        kernel(coords, result)
        det = np.linalg.det(coords[1:] - coords[0])
        np.testing.assert_allclose(result, abs(det) * (np.eye(3) + 1) / 24, atol=1e-14)


def test_constant_table_with_runtime_indices(tmp_path):
    table = np.array([4.0, -2.0, 1.0, 5.0])
    kernel = jax.jit(lambda indices: jax.numpy.asarray(table)[indices])
    indices = np.array([1, 3], dtype=np.int32)
    source = generate_c(jax.export.export(kernel)(indices), "lookup")
    lookup = compile_kernel(source, "lookup", tmp_path)
    lookup.argtypes = [np.ctypeslib.ndpointer(np.int32), np.ctypeslib.ndpointer(np.float64)]
    lookup.restype = None
    result = np.empty(2)
    for selected in (indices, np.array([-1, 0], dtype=np.int32)):
        lookup(selected, result)
        np.testing.assert_array_equal(result, table[selected])


def test_curved_helmholtz_contracts_quadrature_without_point_matrices(tmp_path):
    cell = basix.CellType.tetrahedron
    T = create_topology(cell)
    p2 = basix.create_element(basix.ElementFamily.P, cell, 2)
    V = function_space(T, p2)
    x = function(tensor_product(function_space(T, p2), euclidean_space((3,))), "x")
    mesh = create_mesh(x, euclidean_space((3,)))
    v, u = (function(V, name) for name in ("v", "u"))
    pv, pu = (push_forward(f, mesh, V.law) for f in (v, u))
    a = lower(integral(gradient(pv, mesh) @ gradient(pu, mesh) - pv * pu, mesh))
    rule = basix.make_quadrature(cell, 4)
    runtime = trace(form(a, (v, u)), x, a)
    kernel = jax.jit(trace(form(apply_quadrature(a, *rule), (v, u)), x))
    coordinates = p2.points.copy()
    coordinates[4:, 0] += 0.02

    stages = dict(lowering_stages(jax.export.export(kernel)(coordinates), "helmholtz"))
    # Check after fusion and bufferization, where storage is actually assigned.
    for axes in set(permutations((len(rule[0]), p2.dim, p2.dim))):
        shape = "x".join(map(str, axes))
        assert f"memref<{shape}xf64>" not in stages["loops.mlir"]
    compiled = compile_kernel(stages["helmholtz.c"], "helmholtz", tmp_path)
    compiled.argtypes = [np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")] * 2
    compiled.restype = None
    result = np.empty((p2.dim, p2.dim))
    compiled(coordinates, result)
    np.testing.assert_allclose(result, runtime(coordinates, rule), atol=1e-13)


def test_scalar_reduction(tmp_path):
    values = np.array([1.0, -2.0, 3.0])
    kernel = jax.jit(lambda x: (x * x).sum())
    source = generate_c(jax.export.export(kernel)(values), "energy")
    energy = compile_kernel(source, "energy", tmp_path)
    energy.argtypes = [np.ctypeslib.ndpointer(dtype=np.float64)] * 2
    energy.restype = None
    result = np.array(np.nan)
    energy(values, result)
    np.testing.assert_allclose(result, kernel(values))


def test_heap_temporary_cleanup(tmp_path):
    # The matrix product exceeds the default 32 KiB stack promotion limit.
    values = np.arange(65 * 65, dtype=np.float64).reshape(65, 65) / 1000
    kernel = jax.jit(lambda x: (x @ x).sum(axis=1))
    source = generate_c(jax.export.export(kernel)(values), "row_sums")
    assert source.count("malloc(") == source.count("free(")
    row_sums = compile_kernel(source, "row_sums", tmp_path)
    row_sums.argtypes = [np.ctypeslib.ndpointer(dtype=np.float64)] * 2
    row_sums.restype = None
    result = np.empty(len(values))
    row_sums(values, result)
    np.testing.assert_allclose(result, kernel(values))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_ufcx_tabulate_tensor(tmp_path, dtype):
    def cell(x, w, c):
        return x[:2, None] + w[None, :] * c[0]

    x = np.array([1, 2, 0], dtype=dtype)
    w = np.array([2, 4], dtype=dtype)
    c = np.array([3], dtype=dtype)
    exported = jax.export.export(jax.jit(cell))(x, w, c)
    source = emit_ufcx_tabulate_tensor(exported, "tabulate")
    kernel = compile_kernel(source, "tabulate", tmp_path)
    kernel.argtypes = [np.ctypeslib.ndpointer(dtype=dtype)] * 4 + [ctypes.c_void_p] * 3
    kernel.restype = None
    result = np.array([9, 8, 7, 6], dtype=dtype)
    inputs_before = [array.copy() for array in (w, c, x)]
    expected = result + cell(x, w, c).ravel()
    kernel(result, w, c, x, None, None, None)
    np.testing.assert_allclose(result, expected)
    for array, before in zip((w, c, x), inputs_before, strict=True):
        np.testing.assert_array_equal(array, before)


@pytest.mark.parametrize(
    "contribution",
    [lambda x: x[1::2], lambda x: x.max(), lambda x: (x[:, None] * x[None, :]).reshape(-1)],
)
def test_ufcx_adds_completed_contribution(tmp_path, contribution):
    values = np.array([3.0, 5.0, 2.0, 4.0])
    empty = np.empty(0)
    exported = jax.export.export(jax.jit(lambda x, w, c: contribution(x)))(values, empty, empty)
    source = emit_ufcx_tabulate_tensor(exported, "completed")
    callback = compile_kernel(source, "completed", tmp_path)
    callback.argtypes = [np.ctypeslib.ndpointer(np.float64)] * 4 + [ctypes.c_void_p] * 3
    callback.restype = None

    expected = contribution(values)
    result = np.full(expected.shape, 7.0)
    callback(result, empty, empty, values, None, None, None)
    np.testing.assert_array_equal(result, 7.0 + expected)
    np.testing.assert_array_equal(values, [3, 5, 2, 4])


def test_ufcx_sum_starts_from_scalar_destination(tmp_path):
    values = np.array([-(2.0**54), 1.0])
    empty = np.empty(0)
    exported = jax.export.export(jax.jit(lambda x, w, c: x.sum()))(values, empty, empty)
    source = emit_ufcx_tabulate_tensor(exported, "accumulate")
    callback = compile_kernel(source, "accumulate", tmp_path)
    callback.argtypes = [np.ctypeslib.ndpointer(np.float64)] * 4 + [ctypes.c_void_p] * 3
    callback.restype = None
    # (A + x[0]) + x[1] gives one. Adding A after the reduction gives zero.
    result = np.array(2.0**54)
    callback(result, empty, empty, values, None, None, None)
    assert result == 1


def test_packed_symmetric_gradient_accumulation(tmp_path):
    cell = basix.CellType.tetrahedron
    topology = create_topology(cell)
    p1 = basix.create_element(basix.ElementFamily.P, cell, 1)
    x = function(tensor_product(function_space(topology, p1), euclidean_space((3,))), "x")
    mesh = create_mesh(x, euclidean_space((3,)))
    V = tensor_product(function_space(mesh, p1), euclidean_space((3,)))
    u, v = (function(V, name) for name in ("u", "v"))
    i, j = index("i"), index("j")

    def strain(w):
        g = gradient(w, mesh)
        return num(0.5) * (g[i, j] + g[j, i])

    expr = lower(integral(num(4) * index_sum(strain(v) * strain(u), (i, j)), mesh))
    a = form(apply_quadrature(expr, *basix.make_quadrature(cell, 0)), (v, u))
    source = compile_ufcx_cell(a, x, dtype=np.float64, name="elastic")
    assert "memcpy(" not in source
    kernel = compile_kernel(source, "elastic", tmp_path)
    kernel.argtypes = [np.ctypeslib.ndpointer(np.float64)] * 4 + [ctypes.c_void_p] * 3
    kernel.restype = None

    coords = np.array([[0.1, 0.2, 0], [1.2, 0, 0.3], [0, 0.9, 0], [-0.1, 0.3, 1.1]])
    J = (coords[1:] - coords[0]).T
    gradients = np.vstack((-np.ones(3), np.eye(3))) @ np.linalg.inv(J)
    grad_u = np.einsum("ab,ic->iabc", np.eye(3), gradients)
    eps = 0.5 * (grad_u + grad_u.swapaxes(-1, -2))
    stiffness = 4 * abs(np.linalg.det(J)) / 6 * np.einsum("iabc,jdbc->iajd", eps, eps)
    initial = np.arange(144, dtype=float).reshape(12, 12) / 17
    result = initial.copy()
    empty = np.empty(0)
    for calls in (1, 2):
        kernel(result, empty, empty, coords, None, None, None)
        np.testing.assert_allclose(
            result, initial + calls * stiffness.reshape(12, 12), rtol=1e-13, atol=1e-13
        )


def test_ufcx_curved_p2_accumulates_into_existing_matrix(tmp_path):
    cell = basix.CellType.triangle
    topology = create_topology(cell)
    p2 = basix.create_element(basix.ElementFamily.P, cell, 2)
    x = function(tensor_product(function_space(topology, p2), euclidean_space((2,))), "x")
    mesh = create_mesh(x, euclidean_space((2,)))
    V = function_space(mesh, p2)
    v, u = function(V, "v"), function(V, "u")
    rule = basix.make_quadrature(cell, 4)
    integrand = gradient(v, mesh) @ gradient(u, mesh)
    a = form(apply_quadrature(lower(integral(integrand, mesh)), *rule), (v, u))
    source = compile_ufcx_cell(a, x, dtype=np.float64, name="stiffness")
    callback = compile_kernel(source, "stiffness", tmp_path)
    callback.argtypes = [np.ctypeslib.ndpointer(np.float64)] * 4 + [ctypes.c_void_p] * 3
    callback.restype = None
    coords = p2.points.copy()
    coords[3, 0] += 0.05
    packed = np.pad(coords, ((0, 0), (0, 1)))
    initial = np.arange(36, dtype=np.float64).reshape(6, 6)
    result = initial.copy()
    empty = np.empty(0)
    reference = np.asarray(jax.jit(trace(a, x))(coords))
    for calls in (1, 2):
        callback(result, empty, empty, packed, None, None, None)
        np.testing.assert_allclose(result, initial + calls * reference, atol=1e-13)


@pytest.mark.parametrize("geometry_degree", [1, 2])
def test_shared_transform_in_rectangular_form(geometry_degree, tmp_path):
    cell = basix.CellType.triangle
    topology = create_topology(cell)

    def element(degree):
        return basix.create_element(
            basix.ElementFamily.P, cell, degree, basix.LagrangeVariant.equispaced
        )

    geometry = element(geometry_degree)
    x = function(tensor_product(function_space(topology, geometry), euclidean_space((2,))), "x")
    mesh = create_mesh(x, euclidean_space((2,)))
    test_space, trial_space = (function_space(mesh, element(p)) for p in (2, 3))
    v, u = function(test_space, "v"), function(trial_space, "u")
    expr = lower(integral((gradient(v, mesh) @ gradient(u, mesh)) + num(2.5) * (v * u), mesh))
    a = form(apply_quadrature(expr, *basix.make_quadrature(cell, 5)), (v, u))
    kernel = jax.jit(trace(a, x))
    s, t = geometry.points.T
    coords = np.column_stack((s + 0.1 * t, t + 0.3 * s * t))
    stages = dict(lowering_stages(jax.export.export(kernel)(coords), "mixed"))
    assert ("uflx.metric_product" in stages["linalg.mlir"]) == (geometry_degree == 1)
    run = compile_kernel(stages["mixed.c"], "mixed", tmp_path)
    run.argtypes = [np.ctypeslib.ndpointer(np.float64)] * 2
    run.restype = None
    result = np.empty((element(2).dim, element(3).dim))
    run(coords, result)
    np.testing.assert_allclose(result, kernel(coords), atol=1e-12)
