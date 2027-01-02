# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Spatial operators transform a form's output without transforming its arguments."""

from __future__ import annotations

import pytest

from uflx import (
    arithmetic,
    calculus,
    domains,
    optimisation,
    spaces,
    tensors,
    types,
)
from uflx._src.nodes import AbstractSpace
from uflx._src.passes.applications import applications_expanded
from uflx._src.passes.contracts import core_normal_form
from uflx.calculus import gradient
from uflx.forms import apply, variable
from uflx.passes import expand_applications, lower
from uflx.spaces import dual_space, euclidean_space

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
    P = euclidean_space(1)
    V = space("operator-input", P, scalar_type="real")
    maps = spaces.linear_map_space(V, V)
    A = variable("operator", spaces.linear_map_space(V, maps))
    u, v = variable("u", V), variable("v", V)
    e = apply(gradient(A, P), v, u)
    assert expand_applications(e) is e
    assert applications_expanded(e)
    assert not core_normal_form(e)
    assert lower(e) is e


def test_dual_of_a_real_operator_accepts_the_original_operator_signature():
    P = euclidean_space(1)
    V = space("complex-input", P, scalar_type="complex")
    S = OperatorSpace(P, (V,))
    A = variable("A", S)
    for slot, value in ((S, A), ((S, S), (A, A))):
        ell = variable("ell", dual_space(slot))
        assert ell.argument_spaces == (slot,)
        assert apply(ell, value).argument_spaces == ()


def test_sum_of_integrals_and_cartesian_product():
    from uflx.arithmetic import num
    from uflx.calculus import integral
    from uflx.tensors import tensor

    K, L = euclidean_space(2), euclidean_space(1)
    f, g = num(1), num(2)
    assert integral(f, (K, L)).integration_domain == (K, L)
    for w in (f, tensor((f, g))):
        assert sum([integral(w, K)]) is integral(w, K)
        assert sum(integral(w, m) for m in (K, L)) is integral(w, K) + integral(w, L)


@pytest.mark.parametrize("shape", [(), (2,)])
def test_integration_over_one_factor(shape):
    X = domains.domain("X", 1, spaces.euclidean_space(1))
    Y = domains.domain("Y", 1, spaces.euclidean_space(1))
    W = spaces.function_space("W", (X, Y), spaces.euclidean_space(*shape))
    z = variable("z", W)
    value = calculus.integral(z, X)
    assert value.domain == Y and value.value_shape == shape
    assert value.argument_spaces == ()

    # Only the y derivative passes under the integral.
    expected = calculus.integral(gradient(z)[..., 1], X)
    derivative = gradient(value)[..., 0]
    assert optimisation.lower_optimised(derivative) == optimisation.lower_optimised(expected)

    point = tensors.tensor((arithmetic.num(0.5), calculus.coordinate(Y)[0]))
    sample = lower(apply(z, point))
    assert sample.domain == Y and sample.value_shape == shape


def test_integration_domain_and_constant_fields():
    X = domains.domain("X", 1, spaces.euclidean_space(1))
    Y = domains.domain("Y", 1, spaces.euclidean_space(1))
    value = calculus.integral(arithmetic.num(1), X)
    assert value.integration_domain is X and value.domain is None
    result = optimisation.lower_optimised(gradient(value, Y))
    assert result.domain is Y
    y = variable("y", Y.ambient)
    assert expand_applications(apply(result, y)) == arithmetic.zero((1,), (), (), "real")

    z = variable("z", spaces.function_space("W", (X, Y), spaces.euclidean_space()))
    with pytest.raises(ValueError, match="domain"):
        calculus.integral(z, domains.domain("Z", 1, spaces.euclidean_space(1)))

    repeated = variable("repeated", spaces.function_space("W", (X, X), spaces.euclidean_space()))
    with pytest.raises(ValueError, match="more than once"):
        calculus.integral(repeated, X)
