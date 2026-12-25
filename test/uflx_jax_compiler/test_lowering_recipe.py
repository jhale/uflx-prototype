# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Completed recipes honor output contracts after substitution and extension work."""

import numpy as np

from uflx._src.nodes import DirectionalDerivative, Partial
from uflx._src.passes.contracts import core_normal_form, derivatives_expanded
from uflx.algorithms import walk
from uflx.arithmetic import conjugate, num
from uflx.calculus import directional_derivative
from uflx.forms import dual_space, form, function, partial
from uflx.passes import apply_derivatives, expand_applications, lower
from uflx_jax_compiler.interpreter import trace

from ..uflx.spaces import space


def test_actions_exposed_by_binding_are_finished():
    V = space("nested-actions", None)
    u, v = function(V, "u"), function(V, "v")
    l = function(dual_space(V), "l")
    # Substituting a form for the functional exposes an action on that form.
    wrapper = form(partial(l, conjugate(u)), (l,))
    point = form(num(2) * conjugate(v), (conjugate(v),))
    result = expand_applications(partial(wrapper, point))
    assert all(not isinstance(n, Partial) for n in walk(result))
    assert np.isclose(trace(result, u)(3 + 1j), 2 * (3 - 1j))


def test_derivative_finishes_actions_created_by_dual_direction():
    V = space("dual-direction", None)
    u, v = function(V, "u"), function(V, "v")
    l = function(dual_space(V), "l")
    direction = form(num(2) * conjugate(v), (conjugate(v),))
    e = directional_derivative(partial(l, conjugate(u)), l, l, direction)
    out = apply_derivatives(e)
    assert all(not isinstance(n, Partial | DirectionalDerivative) for n in walk(out))
    assert np.isclose(trace(out, u)(3 + 1j), 2 * (3 - 1j))
    assert not core_normal_form(lower(e))


def test_point_substitution_exposes_action_and_another_derivative():
    V = space("point-actions", None)
    u, v, h = (function(V, name) for name in ("u", "v", "h"))
    l = function(dual_space(V), "l")
    point = form(directional_derivative(conjugate(v) * u, u, u, h), (conjugate(v),))
    e = directional_derivative(partial(l, conjugate(u)) * u, l, point, point)
    out = apply_derivatives(e)
    assert not derivatives_expanded(out)
    assert all(not isinstance(n, Partial) for n in walk(out))
    assert np.isclose(trace(out, u, h)(2, 3), 12)


def test_lowering_a_derivative_in_a_geometry_direction():
    x, h = (function(space("shape-recipe", None), name) for name in ("x", "h"))
    e = directional_derivative(x * x, x, x, h)
    out = lower(e)
    assert not core_normal_form(out)
    assert np.isclose(trace(out, x, h)(2, 3), 12)
