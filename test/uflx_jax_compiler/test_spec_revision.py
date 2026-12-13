# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Regression examples in the order of the revised language chapters."""

from __future__ import annotations

import jax
import numpy as np
import pytest

from uflx import types
from uflx._src.nodes import Determinant
from uflx._src.nodes.structure import expression_operands
from uflx.arithmetic import conjugate, logarithm, square_root
from uflx.calculus import coordinate, directional_derivative, gradient, linearize
from uflx.forms import apply, form, function
from uflx.nodes import Complex, EuclideanSpace, Float, Integer, Zero
from uflx.passes import lower
from uflx.tensors import determinant
from uflx_jax_compiler.interpreter import trace

from ..uflx.library import runtime_array, runtime_extent
from ..uflx.spaces import space


def test_complex_is_a_terminal_and_stays_complex():
    z = Complex(Integer(2), Float(-3.0))
    assert expression_operands(z) == []
    assert z.scalar_type is types.ScalarType.complex
    assert trace(z)() == 2 - 3j
    assert lower(Complex(Integer(1), Integer(0))).scalar_type is types.ScalarType.complex


def test_determinants_require_fixed_dimensions_and_accept_empty_shapes():
    n = runtime_extent("n")
    with pytest.raises(ValueError, match="fixed integers"):
        determinant(runtime_array("A", (n, n)))
    assert isinstance(determinant(runtime_array("A", (2, 2))), Determinant)
    d = determinant(Zero((0, 0), (), (), types.ScalarType.real))
    assert lower(d) is d
    assert trace(d)() == 1
    with pytest.raises(ValueError):
        determinant(runtime_array("rectangular", (2, 3)))


def test_action_conjugation_and_real_to_complex_embedding():
    V = space("V", None)
    u = function(V, "u")
    e = apply(conjugate(form(u, (u,))), (Complex(Integer(2), Integer(3)),))
    assert trace(lower(e))() == 2 + 3j
    f = apply(form(u ** Float(0.5), (u,)), (Integer(-1),))
    assert lower(f).scalar_type is types.ScalarType.complex
    # Embedding via (1 + 0j) * -1 gives -1 - 0j, on the lower side of the cut.
    assert np.isclose(trace(lower(f))(), -1j)


@pytest.mark.parametrize(
    ("operator", "reference"),
    [(square_root, np.sqrt), (logarithm, np.log), (lambda z: z ** Float(0.5), np.sqrt)],
    ids=["sqrt", "log", "power"],
)
def test_principal_complex_branch(operator, reference):
    z = function(space("V", None), "z")
    kernel = trace(operator(z), z)
    points = np.array([complex(-1, 0.0), complex(-1, -0.0), -1 + 1e-6j, -1 - 1e-6j])
    np.testing.assert_allclose(jax.jit(jax.vmap(kernel))(points), reference(points), atol=1e-14)

    # All three functions have derivative 1/4 at 4, including in the imaginary direction.
    _, tangent = jax.jvp(kernel, (complex(4, -0.0),), (1j,))
    np.testing.assert_allclose(tangent, 0.25j)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_complex_square_root_annex_g(dtype):
    z = function(space("complex", None), "z")
    kernel = jax.vmap(trace(square_root(z), z))
    components = [-np.inf, -4.0, -0.0, 0.0, 4.0, np.inf, np.nan]
    points = np.array([complex(x, y) for x in components for y in components], dtype=dtype)
    with np.errstate(invalid="ignore"):
        expected = np.sqrt(points)
    for evaluate in (kernel, jax.jit(kernel)):
        result = np.asarray(evaluate(points))
        assert result.dtype == dtype
        # G.6.5.2 leaves the sign of the infinite imaginary result unspecified here.
        unsigned = np.isneginf(points.real) & np.isnan(points.imag)
        assert np.isinf(result.imag[unsigned]).all()
        for actual, reference in (
            (result.real, expected.real),
            (result.imag[~unsigned], expected.imag[~unsigned]),
        ):
            np.testing.assert_allclose(actual, reference, rtol=2e-7)
            zeros = reference == 0
            np.testing.assert_array_equal(np.signbit(actual[zeros]), np.signbit(reference[zeros]))


def test_derivative_substitutes_the_point_but_leaves_the_direction_alone():
    V = space("R", None, scalar_type=types.ScalarType.real)
    u = function(V, "u")
    e = directional_derivative(u * u, u, Integer(3), u)
    assert np.isclose(trace(lower(e), u)(2), 12)


def test_zero_dimensional_coordinate_gradient_has_empty_shape():
    e = gradient(coordinate(EuclideanSpace((0,), "real")), EuclideanSpace((0,), "real"))
    out = lower(e)
    assert out.value_shape == (0, 0)
    assert trace(out)().shape == (0, 0)


@pytest.mark.parametrize("conjugated", [False, True], ids=["identity", "conjugated-identity"])
def test_real_argument_has_the_same_complex_branch_before_and_after_lowering(conjugated):
    z = function(space("complex", None), "z")
    r = function(space("real", None, scalar_type="real"), "r")
    identity = form(z, (z,))
    if conjugated:
        identity = conjugate(identity)
    root = square_root(apply(identity, (r,)))
    for expression in (root, lower(root)):
        kernel = trace(expression, r)
        for evaluate in (kernel, jax.jit(kernel)):
            assert evaluate(-4.0) == -2j


def test_complex_power_derivative_of_a_negative_real_base():
    z = function(space("complex", None), "z")
    power = Integer(-1) ** z
    differential = directional_derivative(power, z, Complex(Integer(1), Integer(0)), Integer(1))
    np.testing.assert_allclose(trace(lower(differential))(), -1j * np.pi)
    kernel = trace(power, z)
    value, tangent = jax.jvp(kernel, (1 + 0j,), (1 + 0j,))
    assert value == -1
    np.testing.assert_allclose(tangent, -1j * np.pi)


@pytest.mark.parametrize(
    "exponent", [Complex(Integer(0), Float(-0.0)), Zero((), (), (), types.ScalarType.complex)]
)
def test_complex_power_of_zero_has_zero_tangent_at_zero(exponent):
    z = function(space("complex", None), "z")
    power = z**exponent
    expected = trace(lower(directional_derivative(power, z, z, Integer(1))), z)(0j)
    kernel = trace(power, z)
    for evaluate in (kernel, jax.jit(kernel)):
        value, tangent = jax.jvp(evaluate, (0j,), (1 + 0j,))
        assert value == 1
        assert tangent == expected == 0


def test_complex_power_of_one_preserves_the_base_components():
    V = space("complex", None)
    a, b = function(V, "base"), function(V, "exponent")
    values = np.array([1e16j, complex(-4, -0.0)])
    for exponent in (Float(1.0), Complex(Integer(1), Float(-0.0)), b):
        inputs = (a, b) if exponent is b else (a,)
        kernel = jax.vmap(trace(a**exponent, *inputs))
        args = (values, np.ones_like(values)) if exponent is b else (values,)
        for evaluate in (kernel, jax.jit(kernel)):
            result = evaluate(*args)
            np.testing.assert_array_equal(result, values)
            np.testing.assert_array_equal(np.signbit(result.imag), np.signbit(values.imag))


def test_linearize_rejects_a_complex_variable_before_declaring_direction_linearity():
    V = space("complex", None)
    u, v = function(V, "u"), function(V, "v")
    for residual in (form(conjugate(u) * v, (v,)), form(u * conjugate(v), (conjugate(v),))):
        with pytest.raises(ValueError, match="complex_derivative_parts"):
            linearize(residual, u)
