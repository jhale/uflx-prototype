# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Contracts for form construction around one directional derivative primitive."""

import basix
import numpy as np
import pytest

from uflx._src.algorithms.substitution import substitute
from uflx.arithmetic import conjugate, num
from uflx.calculus import coordinate, directional_derivative, gradient
from uflx.forms import apply, form, function, partial
from uflx.geometry import euclidean_space, pull_back
from uflx.nodes import ScalarType
from uflx.passes import apply_derivatives, expand_applications
from uflx.passes import lower as lower_form
from uflx.tensors import determinant, identity, tensor
from uflx_extensions.complex_differentiation import complex_derivative_parts
from uflx_jax_compiler.interpreter import trace

from ..uflx.spaces import space
from ..uflx_basix.meshes import single_cell_mesh


def lower(e):
    return apply_derivatives(expand_applications(e))


def test_material_derivative_at_a_deformation_gradient_on_a_mesh():
    mesh = single_cell_mesh(basix.CellType.triangle)
    X = coordinate(mesh)
    x, y = X[0], X[1]
    u = tensor((x * x, x * y))
    F = function(euclidean_space((2, 2)), "F")
    A = identity(2) + gradient(u, mesh)
    H = tensor((tensor((y, num(2))), tensor((num(3), x))))

    dW = directional_derivative(determinant(F), F, A, H)
    assert dW.domain is apply_derivatives(dW).domain is mesh
    cell = mesh[0]
    evaluate = trace(lower_form(pull_back(dW, cell)), cell.reference_cell, mesh.coordinate_function)
    vertices = np.array([[0, 0], [1, 0], [0, 1]], dtype=float)
    for x0, y0 in ((0.2, 0.3), (0.4, 0.1)):
        # A = [[1 + 2x, 0], [y, 1 + x]]. Contract its cofactor with H.
        expected = (1 + x0) * y0 - 2 * y0 + (1 + 2 * x0) * x0
        assert evaluate([x0, y0], vertices) == pytest.approx(expected)


@pytest.mark.parametrize("body", [conjugate, lambda u: u * conjugate(u)])
def test_both_complex_parts_reconstruct_the_real_differential(body):
    V = space("complex", None)
    u, w, h = (function(V, label) for label in ("u", "w", "h"))
    F = body(u)
    plus = form(complex_derivative_parts(F, u, u, w)[0], (w,))
    minus = form(complex_derivative_parts(F, u, u, w)[1], (conjugate(w),))
    full = apply(plus, (h,)) + apply(minus, (conjugate(h),))
    env = {u: 0.7 + 0.4j, h: 0.2 - 0.6j}
    expected = np.conj(env[h]) if body is conjugate else 2 * np.real(np.conj(env[u]) * env[h])
    assert np.isclose(trace(lower(full), *env)(*env.values()), expected)
    direct = directional_derivative(F, u, u, h)
    assert np.isclose(
        trace(lower(full), *env)(*env.values()),
        trace(lower(direct), *env)(*env.values()),
    )
    if body is conjugate:
        assert np.isclose(trace(lower(apply(plus, (h,))), *env)(*env.values()), 0)


def test_new_argument_follows_existing_form_arguments():
    V = space("real", None, scalar_type=ScalarType.real)
    u, v, w, h = (function(V, label) for label in ("u", "v", "w", "h"))
    F = form(u * u * v, (v,))
    e = form(directional_derivative(F, u, w), (w,))
    assert e.argument_spaces == (V, V)
    applied = lower(partial(e, {w: h}))
    assert applied.argument_spaces == (V,)
    assert np.isclose(trace(applied, u, h)(2, 3, 5), 60)


def test_substitution_avoids_capturing_a_form_direction():
    V = space("capture", None, scalar_type=ScalarType.real)
    u, z, w = (function(V, label) for label in ("u", "z", "w"))
    e = form(directional_derivative(u * z, u, u, w), (w,))
    changed = substitute(e, {z: w})
    assert changed.arguments[0] is not w
    assert np.isclose(trace(lower(changed), u, w)(2, 3, 7), 21)


def test_third_complex_derivative_has_the_expected_multilinear_value():
    V = space("higher", None)
    u = function(V, "u")
    e = u * u * u * u
    for n in range(3):
        e = form(directional_derivative(e, u, u, function(V, f"w{n}")), (function(V, f"w{n}"),))
    args = (0.2 + 0.1j, -0.3j, 0.7 - 0.1j)
    assert e.argument_spaces == (V, V, V)
    x = 0.7 + 0.2j
    assert np.isclose(trace(lower(e), u)(x, *args), 24 * x * np.prod(args))


def test_point_dependencies_remain_free_when_binding_a_fresh_direction():
    V = space("point", None, scalar_type=ScalarType.real)
    u, w, h = (function(V, name) for name in ("u", "w", "h"))
    e = form(directional_derivative(u * u, u, w + num(1), h), (h,))
    assert np.isclose(trace(lower(e), w)(2, 3), 18)
