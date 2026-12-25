"""Evaluate a traced form directly on packed UFCx cell data."""

import basix
import jax
import numpy as np
import pytest

from uflx.calculus import integral
from uflx.forms import function, tensor_product, value_space
from uflx.geometry import create_mesh, push_forward
from uflx.passes import lower
from uflx_basix.basis import BasixBasis
from uflx_basix.cells import cell as reference_cell
from uflx_basix.spaces import function_space
from uflx_extensions.quadrature import apply_quadrature
from uflx_extensions.runtime_arrays import runtime_array
from uflx_jax_compiler.interpreter import trace
from uflx_jax_compiler.ufcx import with_ufcx_cell_inputs


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_ufcx_cell_coefficients_and_constants(dtype):
    cell = basix.CellType.triangle
    T = reference_cell(cell)
    p1 = basix.create_element(basix.ElementFamily.P, cell, 1, dtype=dtype)
    V = function_space(T, p1)
    vector_space = tensor_product(function_space(T, p1), value_space((2,)))
    coordinates = function(vector_space, "x")
    u = function(V, "u")
    v = function(vector_space, "v")
    scale = runtime_array("scale", (), dtype=dtype)
    shift = runtime_array("shift", (2,), dtype=dtype)
    mesh = create_mesh(coordinates, value_space((2,)))
    integrand = push_forward(u, mesh, V.law) * scale + push_forward(v, mesh, V.law) @ shift
    points, weights = basix.make_quadrature(cell, 1)
    weight_input = runtime_array("weights", weights.shape, dtype=dtype)
    expression = apply_quadrature(lower(integral(integrand, mesh)), points, weight_input)
    xyz = np.array([[0, 0, 12], [2, 0, 24], [0, 1, 36]], dtype=dtype)
    dofs = np.array([1, 2, 6, 1, 3, 2, 4, 3, 5], dtype=dtype)
    constants = np.concatenate((np.array([2, 5, -1], dtype=dtype), weights.astype(dtype)))
    operands = (coordinates, u, scale, v, shift, weight_input)
    evaluate = trace(expression, *operands)
    packed, specs = with_ufcx_cell_inputs(evaluate, *operands, dtype=dtype)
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


def test_ufcx_basis_is_neither_a_coefficient_nor_a_coordinate_field():
    cell = basix.CellType.triangle
    p1 = basix.create_element(basix.ElementFamily.P, cell, 1)
    V = tensor_product(function_space(reference_cell(cell), p1), value_space((2,)))
    coordinates = function(V, "x")
    basis = BasixBasis(V.factors[0], 0)
    with pytest.raises(ValueError, match="coordinate field as the first input"):
        with_ufcx_cell_inputs(trace(basis, basis), dtype=np.float64)
    with pytest.raises(ValueError, match="expected a Basix coefficient field"):
        with_ufcx_cell_inputs(
            trace(basis, coordinates, basis), coordinates, basis, dtype=np.float64
        )
    with pytest.raises(ValueError, match="expected a single-cell coordinate field"):
        with_ufcx_cell_inputs(trace(basis, basis), basis, dtype=np.float64)
