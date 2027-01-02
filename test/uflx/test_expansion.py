# SPDX-License-Identifier: MIT
"""Declared field spaces and images of linear expansions."""

from functools import Placeholder

import pytest

from uflx import (
    algorithms,
    binding,
    calculus,
    domains,
    forms,
    nodes,
    optimisation,
    passes,
    spaces,
    tensors,
)
from uflx.arithmetic import boolean, less_than, num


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
    x = forms.variable("x", D.ambient)
    constant = calculus.restrict(forms.operator(c, x), D)
    E = forms.operator(constant, c)
    P0 = spaces.image(E)
    assert E.domain == D
    assert P0.domain == D
    assert spaces.expansion(P0) is E
    assert P0.argument_spaces == ()
    assert forms.compose(a, E, E).argument_spaces == (R, R)

    assert forms.compose(I, E) is E
    assert forms.compose(E, forms.operator(c, c)) is E
    assert spaces.image(forms.compose(I, E)) is P0

    integral = forms.operator(calculus.integral(u, D), u)
    assert forms.compose(forms.compose(integral, I), E) is forms.compose(
        integral, forms.compose(I, E)
    )
    with pytest.raises(ValueError, match="domain"):
        forms.compose(integral, forms.operator(c, c))

    field = forms.apply(E, c)
    assert field.domain == D
    assert passes.expand_applications(forms.apply(field, x)) is c
    gradient = optimisation.lower_optimised(calculus.gradient(field))
    assert gradient.domain is D
    assert isinstance(passes.expand_applications(forms.apply(gradient, x)), nodes.Zero)

    stiffness = forms.operator(calculus.gradient(u) @ calculus.gradient(v), u, v)
    local = optimisation.lower_optimised(forms.compose(stiffness, E, E))
    assert local.domain is D
    assert isinstance(passes.expand_applications(forms.apply(local.opened.body, x)), nodes.Zero)


@pytest.mark.parametrize("dimension", [1, 2])
def test_constant_fields_survive_expansion(dimension):
    D = domains.domain("D", dimension, spaces.euclidean_space(2))
    R = spaces.euclidean_space()
    V = spaces.function_space("V", D, R)
    u = forms.variable("u", V)
    c = forms.variable("c", R)
    x = forms.variable("x", D.ambient)
    constant = calculus.restrict(forms.operator(c, x), D)
    E = forms.operator(constant, c)

    field = passes.expand_applications(forms.apply(E, c))
    assert field is constant
    assert passes.expand_applications(forms.apply(field, x)) is c
    gradient = optimisation.lower_optimised(calculus.gradient(field))
    assert gradient.domain is D
    assert isinstance(passes.expand_applications(forms.apply(gradient, x)), nodes.Zero)

    square = forms.operator(u * u, u)
    composed = forms.compose(square, E)
    assert passes.expand_applications(forms.apply(composed, c)) is field * field

    with pytest.raises(ValueError, match="domain"):
        forms.apply(square, c)

    product = forms.operator(u * c, u, c)
    partial = passes.expand_applications(forms.apply(product, field, Placeholder))
    assert partial.domain == D
    assert passes.expand_applications(forms.apply(partial, c)) is field * c


def test_simplifying_a_field_argument_preserves_its_domain():
    D = domains.domain("D", 1, spaces.euclidean_space(1))
    V = spaces.function_space("V", D, spaces.euclidean_space())
    u = forms.variable("u", V)
    L = forms.variable("L", spaces.dual_space(V))
    x = forms.variable("x", D.ambient)

    expression = forms.apply(L, u - u + num(1))
    one = calculus.restrict(forms.operator(num(1), x), D)
    assert optimisation.lower_optimised(expression) is forms.apply(L, one)


@pytest.mark.parametrize("transform", [optimisation.optimise, optimisation.lower_optimised])
def test_constant_fields_can_be_optimised_independently(transform):
    R = spaces.euclidean_space()
    D = domains.domain("D", 2, spaces.euclidean_space(2))
    K = domains.domain("K", 2, D.ambient)
    V = spaces.function_space("V", D, R)
    u = forms.variable("u", V)
    L = forms.variable("L", spaces.dual_space(V))
    F = forms.variable("F", spaces.function_space("X", K, D.ambient))

    w = u - u + num(1)
    one = transform(w)
    assert one.domain is D
    assert transform(one) is one
    assert transform(one * u) is u
    assert transform(forms.apply(L, one)) is transform(forms.apply(L, w))
    assert transform(calculus.integral(one, D)) is transform(calculus.integral(w, D))

    composed = transform(forms.compose(one, F))
    assert composed.domain is K
    assert binding.free_variables(composed) == ()
    assert composed is transform(forms.compose(w, F))

    predicate = transform(less_than(w, num(3)))
    assert predicate.domain is D
    assert predicate.scalar_type == "boolean"
    assert transform(predicate) is predicate


def test_rewrite_can_return_a_boolean_literal():
    D = domains.domain("D", 2, spaces.euclidean_space(2))
    u = forms.variable("u", spaces.function_space("V", D, spaces.euclidean_space()))
    predicate = less_than(u, u)
    result = algorithms.rewrite(predicate, lambda e: boolean(False) if e is predicate else e)
    assert result is boolean(False)


def test_constant_operator_outputs_keep_their_domains_and_slots():
    D = domains.domain("D", 2, spaces.euclidean_space(2))
    V = spaces.function_space("V", D, spaces.euclidean_space())
    u, v = forms.variable("u", V), forms.variable("v", V)
    w = u - u + num(1)
    lower = optimisation.lower_optimised

    A = forms.operator(w, u)
    assert lower(A).domain is D
    assert lower(forms.apply(lower(A), v)) is lower(w)
    assert lower(forms.operator(A, v)).domain is D
    partial = lower(forms.apply(forms.operator(w, u, v), v))
    assert partial.domain is D
    assert partial.argument_spaces == (V,)

    gradient = lower(calculus.gradient(w))
    assert lower(calculus.gradient(lower(w))) is gradient
    assert lower(u + gradient[0]) is u
    derivative = lower(calculus.gradient(A))
    assert derivative.domain is D
    assert derivative.argument_spaces == (V,)
    assert lower(forms.apply(derivative, v)) is gradient

    L = forms.variable("L", spaces.dual_space(V))
    scaled = lower(w * L)
    assert scaled.domain is D
    assert scaled.argument_spaces == (V,)
    assert lower(forms.apply(scaled, v)) is lower(forms.apply(w * L, v))


def test_composition_preserves_constant_fields_inside_integrals():
    D = domains.domain("D", 1, spaces.euclidean_space(1))
    R = spaces.euclidean_space()
    V = spaces.function_space("V", D, R)
    u, v = (forms.variable(name, V) for name in "uv")
    a, b = (forms.variable(name, R) for name in "ab")
    x = forms.variable("x", D.ambient)
    E = forms.operator(calculus.restrict(forms.operator(a, x), D), a)

    integral = calculus.integral(u * v, D)
    separate = forms.operator(integral, u, v)
    mixed = forms.operator(integral, (u, v))
    direct = forms.apply(separate, forms.apply(E, a), forms.apply(E, b))
    expected = passes.expand_applications(direct)

    independent = forms.compose(separate, E, E)
    grouped = forms.compose(mixed, (E, E))
    assert passes.expand_applications(forms.apply(independent, a, b)) is expected
    assert passes.expand_applications(forms.apply(grouped, (a, b))) is expected


def test_restricted_polynomials():
    D = domains.domain("D", 1, spaces.euclidean_space(1))
    x = calculus.coordinate(D)[0]
    B = tensors.tensor((num(1), x, x * x))
    d = forms.variable("d", spaces.euclidean_space(3))
    E = forms.operator(B @ d, d)
    z = forms.variable("z", spaces.euclidean_space(2))
    R = forms.operator(tensors.tensor((num(0), z[0], z[1])), z)
    E0 = forms.compose(E, R)
    V = spaces.image(E)
    W = spaces.image(E0)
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
    V = spaces.image(E)
    u = forms.variable("u", V)
    a = forms.operator(u * u, u)
    assert a.free_variables == ()
    assert binding.occurs(B, V)
    assert forms.compose(a, spaces.expansion(V)).free_variables == (B,)
    updated = binding.replace(V, {B: A})
    assert spaces.expansion(updated) is forms.operator(A @ d, d)
    assert passes.expand_applications(forms.apply(E, d)) == B @ d


def test_derivative_requires_fixed_spaces():
    R = spaces.euclidean_space()
    x, h, c = (forms.variable(name, R) for name in "xhc")
    V = spaces.image(forms.operator(x * c, c))
    u = forms.variable("u", V)

    # Dependence can be hidden in a space, shared with a value, or confined
    # to the declaration of an unused argument.
    for body in (u, x * u, forms.operator(num(1), u)):
        with pytest.raises(ValueError, match="unresolved geometry or space dependence"):
            passes.apply_derivatives(calculus.directional_derivative(body, x, h))


def test_invalid_expansions():
    D = domains.domain("D", 1, spaces.euclidean_space(1))
    R = spaces.euclidean_space()
    u, v = (forms.variable(name, R) for name in "uv")
    with pytest.raises(TypeError, match="Euclidean space"):
        spaces.function_space("V", D, ())
    with pytest.raises(ValueError, match="unary"):
        spaces.image(forms.operator(u * v, u, v))
    with pytest.raises(ValueError, match="unary"):
        spaces.image(forms.operator(forms.operator(u * v, u), v))
    with pytest.raises(ValueError, match="multilinearity"):
        spaces.image(forms.operator(u * u, u))
    x = calculus.coordinate(D)
    i = tensors.index("i")
    with pytest.raises(ValueError, match="free indices"):
        spaces.image(forms.operator(u * x[i], u))


def test_domain_free_image():
    X = spaces.euclidean_space(2)
    c = forms.variable("c", X)
    E = forms.operator(tensors.tensor((c[0], c[1], c[0] + c[1])), c)
    S = spaces.image(E)
    v = forms.variable("v", S)
    assert S.domain is None
    assert v.value_shape == (3,)
    assert spaces.expansion(S) is E

    A = forms.operator(v + v, v)
    C = spaces.coordinates(S)
    A_hat = forms.compose(C, forms.compose(A, E))
    assert tensors.tensor(A).value_shape == (3, 2)
    assert tensors.tensor(A_hat).value_shape == (2, 2)
    assert forms.inverse(A_hat).argument_spaces == (X,)


def test_image_of_a_field_is_distinct_from_a_constant_field():
    X = spaces.euclidean_space(2)
    c = forms.variable("c", X)
    E = forms.operator(c, c)
    D = domains.domain("D", 2, X)
    V = spaces.function_space("V", D, X)
    x = forms.variable("x", D.ambient)
    constant = spaces.image(forms.operator(calculus.restrict(forms.operator(c, x), D), c))
    assert spaces.image(E).domain is None
    assert constant.domain is D
    assert constant != V

    field = spaces.image(forms.operator(calculus.coordinate(D) @ c, c))
    assert field.domain is D
    with pytest.raises(TypeError, match="domain-independent"):
        spaces.function_space("W", D, field)

    with pytest.raises(ValueError, match="multilinearity"):
        spaces.image(forms.operator(c @ c, c))
