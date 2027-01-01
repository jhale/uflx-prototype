# SPDX-License-Identifier: MIT
"""Symbolic linear maps and their explicit realisations."""

import pytest

from uflx import (
    arithmetic,
    binding,
    calculus,
    domains,
    forms,
    optimisation,
    passes,
    spaces,
    tensors,
)


def test_field_to_array_map():
    D = domains.domain("D", 2, spaces.euclidean_space(2))
    V = spaces.function_space("V", D, spaces.euclidean_space())
    W = spaces.euclidean_space(3)
    T = forms.variable("T", spaces.linear_map_space(V, W))
    v, h = (forms.variable(name, V) for name in "vh")
    y = forms.apply(T, v)
    assert y.domain is None
    assert y.value_shape == (3,)
    assert y.argument_spaces == ()
    assert passes.apply_derivatives(calculus.directional_derivative(y, v, h)) is forms.apply(T, h)

    with pytest.raises(ValueError, match="scalar type"):
        spaces.linear_map_space(V, spaces.euclidean_space(scalar_type="complex"))


def test_mixed_source_and_map_valued_target():
    R = spaces.euclidean_space()
    V = spaces.euclidean_space(2)
    W = spaces.linear_map_space((R, V), spaces.linear_map_space(V, R))
    T = forms.variable("T", W)
    x, y = (forms.variable(name, V) for name in "xy")
    s = forms.variable("s", R)
    assert T.argument_spaces == (V, (R, V))
    pair = forms.apply(T, x, (s, y))
    optimisation.check_multilinear(forms.operator(pair, T, x, (s, y)))
    assert spaces.dual_space((R, V)) is spaces.linear_map_space((R, V), R)
    assert spaces.dual_space(spaces.dual_space((R, V))) == (R, V)


def test_only_open_slots_must_be_linear():
    R = spaces.euclidean_space()
    x, h, t, c = (forms.variable(name, R) for name in "xhtc")
    L = forms.variable("L", spaces.dual_space(R))
    y = forms.apply(L, x)
    evaluate = forms.operator(y, L)
    square = forms.operator(t * t, t)
    assert passes.expand_applications(forms.apply(square, x)) is x * x

    with pytest.raises(ValueError, match="multilinearity"):
        forms.apply(evaluate, square)

    with pytest.raises(ValueError, match="multilinearity"):
        binding.replace(y, {L: square})

    with pytest.raises(ValueError, match="multilinearity"):
        binding.value_substitution({L: square})(y)

    F = forms.operator(c * c * t, c, t)
    scale = forms.apply(F, c)
    result = passes.expand_applications(forms.apply(evaluate, scale))
    assert result is c * c * x
    dy = passes.apply_derivatives(calculus.directional_derivative(y, x, h))
    before = passes.expand_applications(binding.replace(dy, {L: scale}))
    after = passes.apply_derivatives(calculus.directional_derivative(result, x, h))
    assert before is after is c * c * h


def test_complex_linear_maps_and_antiduals():
    C = spaces.euclidean_space(scalar_type="complex")
    maps = spaces.linear_map_space(C, C)
    dual = spaces.dual_space(C)
    assert dual is spaces.linear_map_space(spaces.conjugate_space(C), C)
    assert spaces.dual_space(dual) is C
    assert spaces.dual_space(maps) is spaces.conjugate_space(C)

    z = forms.variable("z", C)
    A = forms.variable("A", maps)
    evaluate = forms.operator(forms.apply(A, z), A)
    identity = forms.operator(z, z)
    assert passes.expand_applications(forms.apply(evaluate, identity)) is z

    for body in (arithmetic.conjugate(z), arithmetic.real_part(z), arithmetic.imaginary_part(z)):
        with pytest.raises(ValueError, match="complex linear"):
            forms.apply(evaluate, forms.operator(body, z))


def test_matrix_columns_follow_the_input_axis():
    M = forms.variable("M", spaces.euclidean_space(2, 3))
    A = forms.as_operator(M)
    x = forms.variable("x", spaces.euclidean_space(3))
    assert passes.expand_applications(forms.apply(A, x)) is M @ x
    assert optimisation.lower_optimised(tensors.as_matrix(A)) is M

    (block,) = optimisation.extract_blocks(A).values()
    assert optimisation.optimise(tensors.transpose(block)) is M

    with pytest.raises(ValueError, match="square"):
        forms.inverse(A)


def test_inverse_before_choosing_a_matrix():
    X = spaces.euclidean_space(2)
    T = forms.variable("T", spaces.linear_map_space(X, X))
    b = forms.variable("b", X)
    solution = forms.apply(forms.inverse(T), b)

    M = forms.variable("M", spaces.euclidean_space(2, 2))
    A = forms.as_operator(M)
    u = binding.replace(solution, {T: A})
    lower = optimisation.lower_optimised
    assert lower(u) == lower(tensors.inverse(M) @ b)

    H = forms.variable("H", M.space)
    K = tensors.inverse(M)
    du = calculus.directional_derivative(u, M, H)
    assert lower(du) == lower(-(K @ H @ K) @ b)


def test_composed_inverse_in_coordinates():
    M = forms.variable("M", spaces.euclidean_space(2, 2))
    A = forms.as_operator(M)
    B = forms.inverse(A)
    for product in (forms.compose(A, B), forms.compose(B, A)):
        assert optimisation.lower_optimised(tensors.as_matrix(product)) is tensors.identity(2)

    assert optimisation.lower_optimised(tensors.as_matrix(forms.inverse(B))) is M


def test_pointwise_matrix_and_nonlinear_operator():
    D = domains.domain("D", 2, spaces.euclidean_space(2))
    G = forms.variable("G", spaces.function_space("G", D, spaces.euclidean_space(2, 2)))
    A = forms.as_operator(G)
    assert optimisation.lower_optimised(tensors.as_matrix(A)) is G

    with pytest.raises(ValueError, match="Euclidean"):
        forms.inverse(A)

    x = forms.variable("x", spaces.euclidean_space(2))
    with pytest.raises(ValueError, match="multilinearity"):
        tensors.as_matrix(forms.operator((x @ x) * x, x))
