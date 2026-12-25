# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

import runpy
from pathlib import Path

import basix
import jax
import numpy as np
import pytest

from uflx.arithmetic import num
from uflx.calculus import directional_derivative, gradient, integral
from uflx.forms import function, tensor_space
from uflx.geometry import create_mesh, euclidean_space
from uflx.passes import lower
from uflx.tensors import index
from uflx_basix.cells import create_topology
from uflx_basix.spaces import function_space, tensor_product
from uflx_extensions.quadrature import evaluate_at_points
from uflx_extensions.runtime_arrays import runtime_array, runtime_extent
from uflx_jax_compiler._evaluation.finite_elements import fields
from uflx_jax_compiler.interpreter import basis_table_requests, trace


def test_fused_geometry_and_assembly_use_fixed_basix_tables(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("fixed-point stiffness should use Basix derivative rows")

    with monkeypatch.context() as patch:
        patch.setattr(jax, "jacfwd", unexpected)
        patch.setattr(jax, "jvp", unexpected)
        patch.setattr(fields, "tabulate_rows", unexpected)
        example = Path(__file__).resolve().parents[2] / "examples" / "precomputed_geometry.py"
        demo = runpy.run_path(str(example))
        kernel = demo["cell_stiffness"]
        coordinates = demo["coordinates"]
        compiled = kernel.lower(coordinates).compile()
        reflected = compiled(coordinates[:, ::-1])
    points, weights = demo["points"], demo["weights"]
    basis = demo["p2"].tabulate(1, points)[1:, :, :, 0]
    jacobians = np.einsum("rqi,ia->qar", basis, coordinates)
    gradients = np.einsum("rqi,qra->qia", basis, np.linalg.inv(jacobians))
    expected = np.einsum(
        "q,qia,qja->ij", weights * abs(np.linalg.det(jacobians)), gradients, gradients
    )
    np.testing.assert_allclose(demo["matrix"], expected, atol=1e-13)
    np.testing.assert_allclose(reflected, expected, atol=1e-13)

    direction = np.sin(coordinates)
    tangent = jax.jvp(kernel, (coordinates,), (direction,))[1]
    h = 1e-5
    difference = (compiled(coordinates + h * direction) - compiled(coordinates - h * direction)) / (
        2 * h
    )
    np.testing.assert_allclose(tangent, difference, rtol=1e-7, atol=1e-9)


def test_standalone_samples_read_supplied_basix_partials():
    T = create_topology(basix.CellType.triangle)
    (K,) = T.cell_types
    p2 = basix.create_element(basix.ElementFamily.P, K.cell_type, 2)
    (U,) = tensor_product(function_space(T, p2), tensor_space((2,)))
    u = function(U, "u")
    points = runtime_array("points", (runtime_extent("n"), 2), dtype=np.float64)
    samples = evaluate_at_points(gradient(gradient(u, K), K), points, index("q"))
    (table,) = basis_table_requests(samples)
    assert table.order == 2 and table.element == p2 and table.point_source is points
    kernel = jax.jit(trace(samples, points, table, u))
    rng = np.random.default_rng(42)
    coefficients = rng.normal(size=(p2.dim, 2))
    for n in (0, 3, 6):
        pts = rng.uniform(0, 0.5, size=(n, 2))
        rows = rng.normal(size=(6, n, p2.dim, 1))
        hessian = rows[
            [[basix.index(2, 0), basix.index(1, 1)], [basix.index(1, 1), basix.index(0, 2)]]
        ]
        expected = np.einsum("abqi,ic->qcab", hessian[..., 0], coefficients)
        np.testing.assert_allclose(kernel(pts, rows, coefficients), expected, atol=1e-13)
    first = evaluate_at_points(gradient(u, K), points, index("q"))
    kernel = jax.jit(trace(first, points, u))
    for sample_points in (pts, pts * 0.5):
        derivatives = p2.tabulate(1, sample_points)[1:, :, :, 0]
        expected = np.einsum("aqi,ic->qca", derivatives, coefficients)
        np.testing.assert_allclose(kernel(sample_points, coefficients), expected, atol=1e-13)
    with pytest.raises(ValueError, match="supplied field"):
        trace(samples, points, table, u)(pts, rows, lambda point: point**2)


def test_trace_requires_lowering():
    T = create_topology(basix.CellType.interval)
    p1 = basix.create_element(basix.ElementFamily.P, basix.CellType.interval, 1)
    x = function(tensor_product(function_space(T, p1), tensor_space((1,))), "x")
    mesh = create_mesh(x, euclidean_space(1))
    volume = integral(num(1), mesh)
    rule = basix.make_quadrature(basix.CellType.interval, 2)
    with pytest.raises(ValueError, match=r"Physical mesh integration.*requires lowering"):
        trace(volume, x, volume)(p1.points, rule)
    lowered_volume = lower(volume)
    np.testing.assert_allclose(trace(lowered_volume, x, lowered_volume)(p1.points, rule), 1.0)
    derivative = directional_derivative(x, x, x, x)
    with pytest.raises(TypeError, match="allow_ad"):
        trace(derivative, x, T, allow_ad=True)
    with pytest.raises(ValueError, match=r"DirectionalDerivative.*requires lowering"):
        trace(derivative, x, T)(p1.points, [0.25])
    evaluate = trace(lower(derivative), x, T)
    np.testing.assert_allclose(evaluate(p1.points, [0.25]), [0.25])
