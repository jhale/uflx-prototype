# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Spatial operators transform a form's output without transforming its arguments."""

from __future__ import annotations

from uflx import types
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
    scalar_type = types.ScalarType.real

    @property
    def domain(self):
        return self._domain

    @property
    def argument_spaces(self):
        return self._argument_spaces


def test_partial_applications_of_transformed_operators_remain_and_are_accepted():
    P = value_space((1,))
    V = space("operator-input", P, scalar_type=types.ScalarType.real)
    A = function(OperatorSpace(P, (V, V)), "operator")
    u, v = function(V, "u"), function(V, "v")
    e = partial(gradient(A, P), v, u)
    assert expand_applications(e) is e
    assert applications_expanded(e)
    assert not core_normal_form(e)
    assert lower(e) is e


def test_dual_of_a_real_operator_accepts_the_original_operator_signature():
    P = value_space((1,))
    V = space("complex-input", P, scalar_type=types.ScalarType.complex)
    S = OperatorSpace(P, (V,))
    A = function(S, "A")
    for slot, value in ((S, A), ((S, S), (A, A))):
        ell = function(dual_space(slot), "ell")
        assert ell.argument_spaces == (slot,)
        assert partial(ell, value).argument_spaces == ()


def test_tuple_integrands_pair_regions_without_changing_cartesian_products():
    import pytest

    from uflx.arithmetic import num
    from uflx.calculus import integral

    K, L = value_space((2,)), value_space((1,))
    f, g = num(1), num(2)
    assert integral(f, (K, L)).integration_domain == (K, L)
    assert integral((f, g), (K, L)) is integral(f, K) + integral(g, L)
    assert integral((f, f), (K, K)) is integral(f, K) + integral(f, K)
    assert integral((f,), (K,)) is integral(f, K)
    with pytest.raises(TypeError, match="tuple of regions"):
        integral((f, g), K)
    with pytest.raises(ValueError, match="one integrand"):
        integral((f, g), (K,))
    with pytest.raises(ValueError, match="at least one"):
        integral((), ())
