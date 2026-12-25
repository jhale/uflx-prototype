# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Spatial operators transform a form's output without transforming its arguments."""

from __future__ import annotations

import numpy as np
import pytest

from uflx._src.nodes import Partial
from uflx._src.passes.contracts import core_normal_form
from uflx._src.passes.lowering import lower_spatial
from uflx.calculus import gradient
from uflx.forms import form, partial
from uflx.geometry import pull_back
from uflx.passes import apply_gradients, expand_pull_backs, lower
from uflx_jax_compiler.interpreter import trace

from ..uflx_basix.test_action_spatial import setup


def test_spatial_passes_revisit_work_exposed_by_application():
    P, K, x, v, _, psi = setup()
    identity = form(v, (v,))
    g = x * x
    pulled = expand_pull_backs(partial(pull_back(identity, psi), g))
    assert pulled is expand_pull_backs(pull_back(g, psi))
    np.testing.assert_allclose(trace(pulled, K)(np.array([0.3])), 1.6**2)

    differentiated = apply_gradients(partial(gradient(identity, P), g))
    assert apply_gradients(differentiated) is differentiated
    np.testing.assert_allclose(trace(differentiated, P)(np.array([0.3])), [0.6])


def value(e, domain, point):
    return np.asarray(trace(lower(e), domain)(np.array([point]))).real


def test_pullback_keeps_the_original_field_argument_and_value():
    P, K, x, _, A, psi = setup()
    g = x * x
    e = pull_back(partial(gradient(A, P), g), psi)
    out = expand_pull_backs(e)
    assert isinstance(out, Partial)
    assert out.arguments[0] == g and out.arguments[0].domain is P
    assert out.argument_spaces == e.argument_spaces
    np.testing.assert_allclose(value(out, K, 0.3), [3 * 1.6**2], atol=1e-6)
    complete = lower(e)
    assert not core_normal_form(complete)
    assert lower_spatial(complete) is complete
    np.testing.assert_allclose(value(complete, K, 0.3), [3 * 1.6**2], atol=1e-5)


@pytest.mark.parametrize("retained", [False, True])
def test_gradient_does_not_count_argument_variation_twice(retained):
    P, _, x, _, A, _ = setup()
    f = gradient(A, P) if retained else A
    e = gradient(partial(f, x * x), P)
    out = apply_gradients(e)
    expected = [[6 * 1.6]] if retained else [3 * 1.6**2]
    np.testing.assert_allclose(value(out, P, 1.6), expected, atol=1e-5)
    complete = lower_spatial(out)
    np.testing.assert_allclose(value(complete, P, 1.6), expected, atol=1e-5)
    assert lower_spatial(complete) is complete
