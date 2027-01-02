# SPDX-License-Identifier: MIT
"""Symbolic linear maps and their explicit realisations."""

import pytest

from uflx import (
    analysis,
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
    analysis.check_multilinear(forms.operator(pair, T, x, (s, y)))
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
    X = spaces.euclidean_space(3)
    A = forms.as_operator(M, X)
    x = forms.variable("x", X)
    assert passes.expand_applications(forms.apply(A, x)) is M @ x
    assert optimisation.lower_optimised(tensors.tensor(A)) is M

    (block,) = analysis.extract_blocks(A).values()
    assert optimisation.optimise(tensors.transpose(block)) is M

    with pytest.raises(ValueError, match="square"):
        forms.inverse(A)


def test_inverse_before_choosing_a_matrix():
    X = spaces.euclidean_space(2)
    T = forms.variable("T", spaces.linear_map_space(X, X))
    b = forms.variable("b", X)
    B = forms.inverse(T)
    assert B is tensors.inverse(T)
    assert B.operand is T
    assert not B.is_pointwise
    solution = forms.apply(B, b)

    M = forms.variable("M", spaces.euclidean_space(2, 2))
    A = forms.as_operator(M, X)
    u = binding.replace(solution, {T: A})
    assert u.operator.operand is A
    assert tensors.inverse(M).is_pointwise
    lower = optimisation.lower_optimised
    assert lower(u) == lower(tensors.inverse(M) @ b)

    H = forms.variable("H", M.space)
    K = tensors.inverse(M)
    du = calculus.directional_derivative(u, M, H)
    assert lower(du) == lower(-(K @ H @ K) @ b)


def test_composed_inverse_in_coordinates():
    M = forms.variable("M", spaces.euclidean_space(2, 2))
    A = forms.as_operator(M, spaces.euclidean_space(2))
    B = forms.inverse(A)
    for product in (forms.compose(A, B), forms.compose(B, A)):
        assert optimisation.lower_optimised(tensors.tensor(product)) is tensors.identity(2)

    assert optimisation.lower_optimised(tensors.tensor(forms.inverse(B))) is M


def test_pointwise_matrix_and_nonlinear_operator():
    D = domains.domain("D", 2, spaces.euclidean_space(2))
    G = forms.variable("G", spaces.function_space("G", D, spaces.euclidean_space(2, 2)))
    A = forms.as_operator(G, spaces.euclidean_space(2))
    assert optimisation.lower_optimised(tensors.tensor(A)) is G

    with pytest.raises(ValueError, match="Euclidean"):
        forms.inverse(A)

    x = forms.variable("x", spaces.euclidean_space(2))
    with pytest.raises(ValueError, match="multilinearity"):
        tensors.tensor(forms.operator((x @ x) * x, x))


@pytest.mark.parametrize(
    "source,target",
    [((), ()), ((), (3,)), ((2, 3), ()), ((2, 3), (4,)), ((3, 3), (3, 3))],
)
def test_tensor_coordinates(source, target):
    X = spaces.euclidean_space(*source)
    T = forms.variable("T", spaces.euclidean_space(*target, *source))
    A = forms.as_operator(T, X)

    assert A.argument_spaces == (X,)
    assert A.value_shape == target
    assert optimisation.lower_optimised(tensors.tensor(A)) is T


def test_tensor_inverse_exchanges_axis_groups():
    X = spaces.euclidean_space(2, 3)
    Y = spaces.euclidean_space(3, 2)
    T = forms.variable("T", spaces.euclidean_space(3, 2, 2, 3))
    A = forms.as_operator(T, X)
    B = forms.inverse(A)
    assert B.argument_spaces == (Y,)
    assert B.value_shape == X.value_shape

    # The inverse reads the flattened input row and output column.
    flat = tensors.tensor(
        tuple(
            tensors.tensor(tuple(T[i, j, k, l] for k in range(2) for l in range(3)))
            for i in range(3)
            for j in range(2)
        )
    )
    lower = optimisation.lower_optimised
    assert lower(tensors.tensor(B)[1, 0, 2, 1]) == tensors.inverse(flat)[3, 5]
    assert lower(tensors.tensor(forms.inverse(B))) is T


def test_multilinear_tensor_preserves_slot_order():
    x = forms.variable("x", spaces.euclidean_space(2))
    y = forms.variable("y", spaces.euclidean_space(3))
    M = forms.variable("M", spaces.euclidean_space(2, 3))
    a = forms.operator(x @ (M @ y), x, y)
    assert optimisation.lower_optimised(tensors.tensor(a)) is M

    with pytest.raises(ValueError, match="trailing axes"):
        forms.as_operator(M, x.space)

    with pytest.raises(ValueError, match="mixed"):
        tensors.tensor(forms.operator(x @ x + y @ y, (x, y)))


def test_inverse_between_field_spaces():
    D = domains.domain("D", 2, spaces.euclidean_space(2))
    V = spaces.function_space("V", D, spaces.euclidean_space())
    W = spaces.function_space("W", D, spaces.euclidean_space(2))
    A = forms.variable("A", spaces.linear_map_space(V, W))
    H = forms.variable("H", A.space)
    B = forms.inverse(A)
    x = forms.variable("x", V)
    y = forms.variable("y", W)
    u = forms.apply(B, y)

    assert B.argument_spaces == (W,)
    assert B.target is V
    assert u.value_shape == ()
    assert optimisation.lower_optimised(u) is u
    assert optimisation.optimise(forms.inverse(B)) is A
    assert optimisation.optimise(forms.apply(A, u)) is y
    assert optimisation.optimise(forms.apply(B, forms.apply(A, x))) is x

    du = calculus.directional_derivative(u, A, H)
    assert passes.apply_derivatives(du) == -forms.apply(B, forms.apply(H, u))


def test_inverse_from_a_dual_space():
    D = domains.domain("D", 2, spaces.euclidean_space(2))
    V = spaces.function_space("V", D, spaces.euclidean_space())
    dual = spaces.dual_space(V)
    A = forms.variable("A", spaces.linear_map_space(V, dual))
    b = forms.variable("b", dual)
    B = forms.inverse(A)
    u = forms.apply(B, b)

    assert A.argument_spaces == (V, V)
    assert B.argument_spaces == (dual,)
    assert forms.inverse(B).argument_spaces == A.argument_spaces
    assert u.domain is D
    assert optimisation.lower_optimised(u) is u

    v = forms.variable("v", V)
    H = forms.variable("H", A.space)
    du = calculus.directional_derivative(u, A, H)
    variation = forms.operator(forms.apply(H, v, u), v)
    assert passes.apply_derivatives(du) == -forms.apply(B, variation)
