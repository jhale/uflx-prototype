# SPDX-License-Identifier: MIT
"""Function spaces specified by values or by one linear representation."""

import pytest

from uflx import binding, calculus, domains, forms, nodes, optimisation, passes, tensors
from uflx.arithmetic import num


def test_identity_and_constant_fields():
    D = domains.domain("D", 1, 1)
    R = forms.value_space()
    V = forms.function_space("V", D, R)
    u, v = (forms.function(V, name) for name in "uv")
    a = forms.form(calculus.integral(u * v, D), u, v)
    I = forms.expansion(V)
    assert I is forms.form(u, u)
    assert forms.compose(a, I, I) is a

    c = forms.function(R, "c")
    E = forms.form(c, c)
    P0 = forms.function_space("P0", D, E)
    assert E.domain is None
    assert P0.domain == D
    assert forms.expansion(P0) is E
    assert P0.argument_spaces == ()
    assert forms.compose(a, E, E).argument_spaces == (R, R)
    stiffness = forms.form(calculus.gradient(u) @ calculus.gradient(v), u, v)
    local = optimisation.lower_optimised(forms.compose(stiffness, E, E))
    assert isinstance(local.opened.body, nodes.Zero)


def test_restricted_polynomials():
    D = domains.domain("D", 1, 1)
    x = calculus.coordinate(D)[0]
    B = tensors.tensor((num(1), x, x * x))
    d = forms.function(forms.value_space((3,)), "d")
    E = forms.form(B @ d, d)
    z = forms.function(forms.value_space((2,)), "z")
    R = forms.form(tensors.tensor((num(0), z[0], z[1])), z)
    E0 = forms.compose(E, R)
    V = forms.function_space("P", D, E)
    W = forms.function_space("P", D, E0)
    assert V != W
    assert V.value_shape == W.value_shape == ()
    assert W.scalar_type == "real"
    assert forms.expansion(W).argument_spaces == (z.space,)
    u, v = (forms.function(V, name) for name in "uv")
    a = forms.form(calculus.integral(u * v, D), u, v)
    assert forms.compose(a, E0, E0) is forms.compose(forms.compose(a, E, E), R, R)


def test_expansion_dependencies():
    D = domains.domain("D", 1, 1)
    W = forms.function_space("W", D, forms.value_space((3,)))
    B, A = (forms.function(W, name) for name in ("B", "A"))
    d = forms.function(forms.value_space((3,)), "d")
    E = forms.form(B @ d, d)
    V = forms.function_space("V", D, E)
    u = forms.function(V, "u")
    a = forms.form(u * u, u)
    assert a.free_functions == ()
    assert binding.occurs(B, V)
    assert forms.compose(a, forms.expansion(V)).free_functions == (B,)
    updated = binding.replace(V, {B: A})
    assert forms.expansion(updated) is forms.form(A @ d, d)
    assert passes.expand_applications(forms.partial(E, d)) == B @ d


def test_invalid_expansions():
    D = domains.domain("D", 1, 1)
    R = forms.value_space()
    u, v = (forms.function(R, name) for name in "uv")
    with pytest.raises(TypeError, match="value space"):
        forms.function_space("V", D, ())
    with pytest.raises(ValueError, match="unary"):
        forms.function_space("V", D, forms.form(u * v, u, v))
    with pytest.raises(ValueError, match="unary"):
        forms.function_space("V", D, forms.form(forms.form(u * v, u), v))
    with pytest.raises(ValueError, match="multilinearity"):
        forms.function_space("V", D, forms.form(u * u, u))
    x = calculus.coordinate(D)
    i = tensors.index("i")
    with pytest.raises(ValueError, match="free indices"):
        forms.function_space("V", D, forms.form(u * x[i], u))
    with pytest.raises(ValueError, match="same domain"):
        forms.function_space("V", domains.domain("other", 1, 1), forms.form(u * x, u))
