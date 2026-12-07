"""Compile and run generated C kernels."""

import ctypes
import shutil
import subprocess
from itertools import permutations

import basix
import jax
import numpy as np
import pytest

from uflx.calculus import gradient, integral
from uflx.forms import form, function
from uflx.geometry import create_mesh, euclidean_space, push_forward
from uflx.passes import lower
from uflx_basix.cells import create_topology
from uflx_basix.spaces import function_space
from uflx_extensions.quadrature import apply_quadrature
from uflx_jax_compiler.emitc import _require_mlir_tools, generate_c, lowering_stages
from uflx_jax_compiler.interpreter import trace
from uflx_jax_compiler.ufcx import emit_ufcx_tabulate_tensor


@pytest.fixture(scope="module", autouse=True)
def require_emitc_tools():
    if not all(shutil.which(tool) for tool in ("clang-format", "cc")):
        pytest.skip("requires clang-format and a C compiler")
    try:
        _require_mlir_tools()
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
    x = function(function_space(T, p1, shape=(3,)), "x")
    mesh = create_mesh(x, euclidean_space(3))
    u, v = function(V, "u"), function(V, "v")
    gu, gv = (gradient(push_forward(f, mesh, V.law), mesh) for f in (u, v))
    a = lower(integral(gv @ gu, mesh))
    form_a = form(apply_quadrature(a, *basix.make_quadrature(cell, 0)), (v, u))
    kernel = jax.jit(trace(form_a, x))

    vertices = np.array([[0.2, 0, 0.3], [1.3, 0.1, 0], [0, 1.2, 0.1], [0.1, 0.2, 1.1]])
    source = generate_c(jax.export.export(kernel)(vertices), "stiffness")
    stiffness = compile_kernel(source, "stiffness", tmp_path)
    stiffness.argtypes = [
        np.ctypeslib.ndpointer(dtype=np.float64, shape=shape, flags="C_CONTIGUOUS")
        for shape in ((4, 3), (4, 4))
    ]
    stiffness.restype = None
    result = np.empty((4, 4))
    stiffness(vertices, result)
    np.testing.assert_allclose(result, kernel(vertices), atol=1e-13)


def test_curved_helmholtz_contracts_quadrature_without_point_matrices(tmp_path):
    cell = basix.CellType.tetrahedron
    T = create_topology(cell)
    p2 = basix.create_element(basix.ElementFamily.P, cell, 2)
    V = function_space(T, p2)
    x = function(function_space(T, p2, shape=(3,)), "x")
    mesh = create_mesh(x, euclidean_space(3))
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
