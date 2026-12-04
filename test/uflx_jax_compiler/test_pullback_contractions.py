# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Shared transformation laws preserve canonical cell geometry and gradient values."""

import numpy as np
import pytest

from uflx._src.nodes import Gradient, TransformationLaw
from uflx._src.rules.coordinates import transformed
from uflx.arithmetic import num
from uflx.calculus import coordinate, gradient
from uflx.forms import function
from uflx.geometry import cell_map, pull_back
from uflx.passes import expand_pull_backs
from uflx.tensors import tensor
from uflx_jax_compiler.interpreter import trace

from ..uflx.spaces import space
from ..uflx_basix.test_pullback_contractions import geometry
from .quadrature import lower_with_bindings


@pytest.mark.parametrize("vector", [False, True])
def test_gradient_pullback_uses_covariant_law_for_scalar_and_vector_fields(vector):
    _, x, _, D = geometry()
    u = function(space("physical-field", D, value_shape=(2,) if vector else ()), "u")
    C = cell_map(D, 0)
    original = pull_back(gradient(u, D), C)
    actual = expand_pull_backs(original)
    expected = transformed(
        Gradient(expand_pull_backs(pull_back(u, C)), C.reference_cell),
        TransformationLaw(("covariant",), 0),
        C,
    )
    assert actual is expected
    assert actual.value_shape == original.value_shape
    assert actual.free_indices == original.free_indices
    assert actual.argument_spaces == original.argument_spaces
    assert actual.domain is original.domain
    # Straight curve (t, 2t) in R^2: the tangent projection of (1,0) is (1,2)/5.
    # Component two, for a vector field, has ambient gradient (0,1).
    t = coordinate(C.reference_cell)[0]
    env = {x: {0: tensor((t, num(2) * t))}}
    env[u] = coordinate(D) if vector else coordinate(D)[0]
    out = lower_with_bindings(actual, env)
    value = trace(out, C.reference_cell)([0.3])
    desired = np.array([[1, 2], [2, 4]]) / 5 if vector else np.array([1, 2]) / 5
    np.testing.assert_allclose(value, desired, atol=1e-6)
