"""Evaluate a traced form directly on packed UFCx cell data."""

import basix
import jax
import numpy as np
import pytest

from uflx.calculus import integral
from uflx.forms import function
from uflx.geometry import create_mesh, euclidean_space, push_forward
from uflx.passes import lower
from uflx_basix.cells import create_topology
from uflx_basix.spaces import function_space
from uflx_extensions.quadrature import apply_quadrature
from uflx_extensions.runtime_arrays import runtime_array
from uflx_jax_compiler.interpreter import trace
from uflx_jax_compiler.ufcx import with_ufcx_cell_inputs


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_ufcx_cell_coefficients_and_constants(dtype):
    cell = basix.CellType.triangle
    T = create_topology(cell)
    p1 = basix.create_element(basix.ElementFamily.P, cell, 1, dtype=dtype)
    V = function_space(T, p1)
    vector_space = function_space(T, p1, shape=(2,))
    coordinates = function(vector_space, "x")
    u = function(V, "u")
    v = function(vector_space, "v")
    scale = runtime_array("scale", (), dtype=dtype)
    shift = runtime_array("shift", (2,), dtype=dtype)
    mesh = create_mesh(coordinates, euclidean_space(2))
    integrand = (
        push_forward(u, mesh, V.law) * scale + push_forward(v, mesh, vector_space.law) @ shift
    )
    points, weights = basix.make_quadrature(cell, 1)
    weight_input = runtime_array("weights", weights.shape, dtype=dtype)
    expression = apply_quadrature(lower(integral(integrand, mesh)), points, weight_input)
    xyz = np.array([[0, 0, 12], [2, 0, 24], [0, 1, 36]], dtype=dtype)
    dofs = np.array([1, 2, 6, 1, 3, 2, 4, 3, 5], dtype=dtype)
    constants = np.concatenate((np.array([2, 5, -1], dtype=dtype), weights.astype(dtype)))
    operands = (coordinates, u, scale, v, shift, weight_input)
    evaluate = trace(expression, *operands)
    packed, specs = with_ufcx_cell_inputs(evaluate, operands, dtype=dtype)
    weighted_load = jax.jit(packed)
    inputs = (xyz.ravel(), dofs, constants)
    assert specs == tuple(jax.ShapeDtypeStruct(array.shape, dtype) for array in inputs)
    value = weighted_load(*inputs)
    assert value.dtype == dtype
    # Unit area; means of the linear fields are 3 and (2, 4).
    np.testing.assert_allclose(value, 3 * 2 + 2 * 5 - 4)

    with pytest.raises(ValueError, match="coordinate_dofs shape"):
        weighted_load.lower(jax.ShapeDtypeStruct((3, 3), dtype), dofs, constants)
    with pytest.raises(ValueError, match="w shape"):
        weighted_load.lower(inputs[0], jax.ShapeDtypeStruct((10,), dtype), constants)
    with pytest.raises(ValueError, match="c shape"):
        weighted_load.lower(inputs[0], dofs, jax.ShapeDtypeStruct((2,), dtype))
    with pytest.raises(TypeError, match="w dtype"):
        weighted_load.lower(inputs[0], jax.ShapeDtypeStruct(dofs.shape, np.int32), constants)


@pytest.mark.parametrize("degree", [2, 3, 4])
def test_gradient_tensor_and_fallback(degree):
    from uflx.calculus import gradient
    from uflx.forms import form
    from uflx.tensors import determinant, tensor
    from uflx_jax_compiler._specializations.gradient_tensor import gradient_tensor_kernel

    cell = basix.CellType.tetrahedron
    topology = create_topology(cell)
    p1 = basix.create_element(basix.ElementFamily.P, cell, 1)
    element = basix.create_element(
        basix.ElementFamily.P, cell, degree, basix.LagrangeVariant.equispaced
    )
    x = function(function_space(topology, p1, shape=(3,)), "x")
    mesh = create_mesh(x, euclidean_space(3))
    space = function_space(mesh, element, shape=(3,))
    u, v, w = (function(space, name) for name in ("u", "v", "w"))
    rule = basix.make_quadrature(cell, max(4, 3 * (degree - 1)))

    def discrete(expr):
        return form(apply_quadrature(lower(integral(expr, mesh)), *rule), (v, w))

    term = gradient(u, mesh)[2, 1] * gradient(v, mesh)[1, 0] * gradient(w, mesh)[0, 2]
    # Symbolic determinant derivatives contain matrices with a different slot in each row.
    rows = tuple(
        tensor(tuple(gradient(f, mesh)[i, j] for j in range(3))) for i, f in enumerate((u, v, w))
    )
    tangent = discrete(term + determinant(tensor(rows)))
    traced = []

    def trace_integrand(expression, *inputs):
        traced.append(expression)
        return trace(expression, *inputs)

    factor = gradient_tensor_kernel(tangent, (x, u), trace_integrand=trace_integrand)
    assert factor is not None
    points = np.asarray([[0, 0, 0], [1, 0.1, 0], [0, 1, 0.1], [0.2, 0, 1]])
    num_dofs = 3 * element.dim
    data = points, np.random.default_rng(41).normal(size=num_dofs)
    expected = jax.jit(trace(tangent, x, u))(*data)
    np.testing.assert_allclose(
        jax.jit(factor)(*data).reshape(num_dofs, num_dofs), expected, atol=1e-12
    )
    for integrand in (term + v[1] * w[0], term * gradient(v, mesh)[0, 1]):
        assert (
            gradient_tensor_kernel(discrete(integrand), (x, u), trace_integrand=trace_integrand)
            is None
        )
    assert len(traced) == 1
