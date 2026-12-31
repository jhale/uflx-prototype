# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Spatial operators transform a form's output without transforming its arguments."""

from __future__ import annotations

import pytest

from uflx import arithmetic, calculus, forms, geometry, optimisation, tensors, types
from uflx._src.nodes import AbstractSpace
from uflx._src.passes.applications import applications_expanded
from uflx._src.passes.contracts import core_normal_form
from uflx.calculus import gradient
from uflx.forms import dual_space, function, partial, value_space
from uflx.passes import expand_applications, lower

from .spaces import space


class OperatorSpace(AbstractSpace):
    """A library-supplied operator with field-valued output and specified slots."""

    identifier = "test.OperatorSpace"
    _domain: types.SpatialDomain
    _argument_spaces: tuple
    value_shape = ()
    scalar_type = "real"

    @property
    def domain(self):
        return self._domain

    @property
    def argument_spaces(self):
        return self._argument_spaces


def test_partial_applications_of_transformed_operators_remain_and_are_accepted():
    P = value_space((1,))
    V = space("operator-input", P, scalar_type="real")
    A = function(OperatorSpace(P, (V, V)), "operator")
    u, v = function(V, "u"), function(V, "v")
    e = partial(gradient(A, P), v, u)
    assert expand_applications(e) is e
    assert applications_expanded(e)
    assert not core_normal_form(e)
    assert lower(e) is e


def test_dual_of_a_real_operator_accepts_the_original_operator_signature():
    P = value_space((1,))
    V = space("complex-input", P, scalar_type="complex")
    S = OperatorSpace(P, (V,))
    A = function(S, "A")
    for slot, value in ((S, A), ((S, S), (A, A))):
        ell = function(dual_space(slot), "ell")
        assert ell.argument_spaces == (slot,)
        assert partial(ell, value).argument_spaces == ()


def test_sum_of_integrals_and_cartesian_product():
    from uflx.arithmetic import num
    from uflx.tensors import tensor

    from ..testutil import integrate

    K, L = value_space((2,)), value_space((1,))
    f, g = num(1), num(2)
    assert integrate(f, (K, L)).form.integration_domain == (K, L)
    for w in (f, tensor((f, g))):
        assert sum([integrate(w, K)]) is integrate(w, K)
        assert sum(integrate(w, m) for m in (K, L)) is integrate(w, K) + integrate(w, L)


@pytest.mark.parametrize("shape", [(), (2,)])
def test_integration_over_one_factor(shape):
    X = geometry.domain("X", 1, 1)
    Y = geometry.domain("Y", 1, 1)
    W = forms.function_space("W", (X, Y), shape)
    z = function(W, "z")
    I = calculus.integral_operator(W, X)
    value = partial(I, z)
    assert I.argument_spaces == (W,)
    assert value.domain == Y and value.value_shape == shape
    assert value.argument_spaces == ()

    # Only the y derivative passes under the integral.
    expected = partial(I, gradient(z)[..., 1])
    derivative = gradient(value)[..., 0]
    assert optimisation.lower_optimised(derivative) == optimisation.lower_optimised(expected)

    point = geometry.domain_map(value_space((0,)), tensors.tensor((arithmetic.num(0.5),)), X)
    sample = lower(calculus.evaluate_at(z, point))
    assert sample.domain == Y and sample.value_shape == shape


def test_integration_domain_and_constant_fields():
    X = geometry.domain("X", 1, 1)
    Y = geometry.domain("Y", 1, 1)
    W = forms.function_space("W", (X, Y), ())
    I = calculus.integral_operator(W, X)
    value = partial(I, arithmetic.num(1))
    assert value.domain == Y
    assert optimisation.lower_optimised(gradient(value)) == arithmetic.zero((1,), (), (), "real")

    with pytest.raises(ValueError, match="domain"):
        calculus.integral_operator(W, geometry.domain("Z", 1, 1))

    with pytest.raises(ValueError, match="more than once"):
        calculus.integral_operator(forms.function_space("W", (X, X), ()), X)
