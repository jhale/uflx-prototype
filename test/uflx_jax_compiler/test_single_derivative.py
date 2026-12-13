# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Contracts for form construction around one directional derivative primitive."""

import basix
import numpy as np
import pytest

from uflx import types
from uflx._src.algorithms.substitution import substitute
from uflx._src.algorithms.traversal import preorder
from uflx.arithmetic import conjugate, num
from uflx.calculus import coordinate, directional_derivative, gradient, integral
from uflx.forms import apply, form, function, partial
from uflx.geometry import euclidean_space, pull_back
from uflx.nodes import Integral
from uflx.passes import apply_derivatives, expand_applications
from uflx.passes import lower as lower_form
from uflx.tensors import determinant, identity, tensor
from uflx_basix.cells import cell
from uflx_basix.spaces import function_space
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
    evaluate = trace(lower_form(pull_back(dW, cell)), cell.source, mesh.coordinate_function)
    vertices = np.array([[0, 0], [1, 0], [0, 1]], dtype=float)
    for x0, y0 in ((0.2, 0.3), (0.4, 0.1)):
        # A = [[1 + 2x, 0], [y, 1 + x]]. Contract its cofactor with H.
        expected = (1 + x0) * y0 - 2 * y0 + (1 + 2 * x0) * x0
        assert evaluate([x0, y0], vertices) == pytest.approx(expected)


def test_pointwise_derivative_through_explicit_forms_and_shadowed_slots():
    line = euclidean_space((1,))
    x = coordinate(line)[0]
    q = function(euclidean_space(), "q")
    r = function(q.space, "r")
    local = form(q * q * r, (r,))
    # r is bound inside local and free in the argument passed to it.
    body = apply(local, (r,))
    d = directional_derivative(body, (q, r), (x, x * x), (num(1), num(2)))
    free_slot = directional_derivative(local, (q, r), (x, x * x), (num(1), num(2)))
    for z in (0.25, 0.75):
        assert trace(apply_derivatives(d), line)([z]) == pytest.approx(2 * z**3 + 2 * z**2)
        filled = apply(apply_derivatives(free_slot), (num(3),))
        assert trace(lower_form(filled), line)([z]) == pytest.approx(6 * z)


def test_mixed_derivative_of_a_local_parameter_times_a_functional():
    interval = basix.CellType.interval
    P = cell(interval, label="evaluation")
    Q = cell(interval, label="integration")
    x = coordinate(P)[0]
    y = coordinate(Q)[0]
    q = function(euclidean_space(), "q")
    p1 = basix.create_element(basix.ElementFamily.P, interval, 1)
    b = function(function_space(Q, p1), "b")
    d = directional_derivative(q * integral(b * b, Q), (q, b), (x, y), (num(1), y * y))
    out = lower_form(d)
    assert d.domain is out.domain is P
    rules = {
        n: basix.make_quadrature(interval, 4) for n in preorder(out) if isinstance(n, Integral)
    }
    evaluate = trace(out, P, *rules)
    # Integral of y² plus 2x times the integral of y³ on the unit interval.
    for z in (0.2, 0.6):
        assert evaluate([z], *rules.values()) == pytest.approx(1 / 3 + z / 2)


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
    V = space("real", None, scalar_type=types.ScalarType.real)
    u, v, w, h = (function(V, label) for label in ("u", "v", "w", "h"))
    F = form(u * u * v, (v,))
    e = form(directional_derivative(F, u, w), (w,))
    assert e.argument_spaces == (V, V)
    applied = lower(partial(e, {w: h}))
    assert applied.argument_spaces == (V,)
    assert np.isclose(trace(applied, u, h)(2, 3, 5), 60)


def test_substitution_avoids_capturing_a_form_direction():
    V = space("capture", None, scalar_type=types.ScalarType.real)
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
    V = space("point", None, scalar_type=types.ScalarType.real)
    u, w, h = (function(V, name) for name in ("u", "w", "h"))
    e = form(directional_derivative(u * u, u, w + num(1), h), (h,))
    assert np.isclose(trace(lower(e), w)(2, 3), 18)
