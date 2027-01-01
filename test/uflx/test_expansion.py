# SPDX-License-Identifier: MIT
"""Function spaces specified by values or by one linear representation."""

import pytest

from uflx import binding, calculus, domains, forms, nodes, optimisation, passes, spaces, tensors
from uflx.arithmetic import num


def test_identity_and_constant_fields():
    D = domains.domain("D", 1, spaces.euclidean_space(1))
    R = spaces.euclidean_space()
    V = spaces.function_space("V", D, R)
    u, v = (forms.variable(name, V) for name in "uv")
    a = forms.operator(calculus.integral(u * v, D), u, v)
    I = spaces.expansion(V)
    assert I is forms.operator(u, u)
    assert forms.compose(a, I, I) is a

    c = forms.variable("c", R)
    E = forms.operator(c, c)
    P0 = spaces.function_space("P0", D, E)
    assert E.domain is None
    assert P0.domain == D
    assert spaces.expansion(P0) is E
    assert P0.argument_spaces == ()
    assert forms.compose(a, E, E).argument_spaces == (R, R)
    stiffness = forms.operator(calculus.gradient(u) @ calculus.gradient(v), u, v)
    local = optimisation.lower_optimised(forms.compose(stiffness, E, E))
    assert isinstance(local.opened.body, nodes.Zero)


def test_restricted_polynomials():
    D = domains.domain("D", 1, spaces.euclidean_space(1))
    x = calculus.coordinate(D)[0]
    B = tensors.tensor((num(1), x, x * x))
    d = forms.variable("d", spaces.euclidean_space(3))
    E = forms.operator(B @ d, d)
    z = forms.variable("z", spaces.euclidean_space(2))
    R = forms.operator(tensors.tensor((num(0), z[0], z[1])), z)
    E0 = forms.compose(E, R)
    V = spaces.function_space("P", D, E)
    W = spaces.function_space("P", D, E0)
    assert V != W
    assert V.value_shape == W.value_shape == ()
    assert W.scalar_type == "real"
    assert spaces.expansion(W).argument_spaces == (z.space,)
    u, v = (forms.variable(name, V) for name in "uv")
    a = forms.operator(calculus.integral(u * v, D), u, v)
    assert forms.compose(a, E0, E0) is forms.compose(forms.compose(a, E, E), R, R)


def test_expansion_dependencies():
    D = domains.domain("D", 1, spaces.euclidean_space(1))
    W = spaces.function_space("W", D, spaces.euclidean_space(3))
    B, A = (forms.variable(name, W) for name in ("B", "A"))
    d = forms.variable("d", spaces.euclidean_space(3))
    E = forms.operator(B @ d, d)
    V = spaces.function_space("V", D, E)
    u = forms.variable("u", V)
    a = forms.operator(u * u, u)
    assert a.free_variables == ()
    assert binding.occurs(B, V)
    assert forms.compose(a, spaces.expansion(V)).free_variables == (B,)
    updated = binding.replace(V, {B: A})
    assert spaces.expansion(updated) is forms.operator(A @ d, d)
    assert passes.expand_applications(forms.apply(E, d)) == B @ d


def test_invalid_expansions():
    D = domains.domain("D", 1, spaces.euclidean_space(1))
    R = spaces.euclidean_space()
    u, v = (forms.variable(name, R) for name in "uv")
    with pytest.raises(TypeError, match="Euclidean space"):
        spaces.function_space("V", D, ())
    with pytest.raises(ValueError, match="unary"):
        spaces.function_space("V", D, forms.operator(u * v, u, v))
    with pytest.raises(ValueError, match="unary"):
        spaces.function_space("V", D, forms.operator(forms.operator(u * v, u), v))
    with pytest.raises(ValueError, match="multilinearity"):
        spaces.function_space("V", D, forms.operator(u * u, u))
    x = calculus.coordinate(D)
    i = tensors.index("i")
    with pytest.raises(ValueError, match="free indices"):
        spaces.function_space("V", D, forms.operator(u * x[i], u))
    with pytest.raises(ValueError, match="same domain"):
        spaces.function_space(
            "V", domains.domain("other", 1, spaces.euclidean_space(1)), forms.operator(u * x, u)
        )
