# SPDX-License-Identifier: MIT
"""Trace a mapped array literal through the same path as a runtime operand."""

import jax
import numpy as np

from uflx.forms import form, function, partial, value_space
from uflx.passes import expand_applications
from uflx_extensions.literals import array
from uflx_jax_compiler.interpreter import trace


def test_fixed_matrix():
    A = function(value_space((3, 2)), "A")
    x = function(value_space((2,)), "x")
    matrix = np.arange(6.0).reshape(3, 2)
    values = np.array([3.0, -2.0])
    fixed = expand_applications(partial(form(A @ x, (A, x)), array(matrix)))
    with jax.enable_x64():
        kernel = jax.jit(trace(fixed))
        np.testing.assert_array_equal(kernel(values), matrix @ values)
        np.testing.assert_array_equal(jax.jacfwd(kernel)(values), matrix)
