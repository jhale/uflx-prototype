# SPDX-License-Identifier: MIT
"""Restriction of ambient maps and parent fields."""

import pytest

from uflx import binding, calculus, domains, forms, geometry, nodes, optimisation, passes, spaces


def test_restriction_binds_only_the_point():
    plane = spaces.euclidean_space(2)
    D = domains.domain("D", 2, plane)
    B = domains.facet("B", D)
    x = forms.variable("x", plane)
    a = forms.variable("a", spaces.euclidean_space())
    polynomial = forms.operator(a * x[0] * x[1], x)
    u = calculus.restrict(polynomial, D)

    assert u.domain == D
    assert u.argument_spaces == ()
    assert binding.free_variables(u) == (a,)
    assert calculus.restrict(u, D) is u
    assert calculus.restrict(u, B) is calculus.restrict(polynomial, B)
    assert calculus.restrict(forms.operator(x, x), D) is calculus.coordinate(D)
    assert calculus.restrict(calculus.coordinate(D), B) is calculus.coordinate(B)

    point = forms.variable("p", plane)
    value = forms.apply(u, point)
    assert passes.expand_applications(value) == a * point[0] * point[1]

    b = forms.variable("b", spaces.euclidean_space())
    derivative = calculus.directional_derivative(u, a, b)
    assert optimisation.lower_optimised(
        forms.apply(derivative, point)
    ) == optimisation.lower_optimised(b * point[0] * point[1])


def test_symbolic_operator_composition_waits_for_a_point():
    plane = spaces.euclidean_space(2)
    D = domains.domain("D", 2, plane)
    A = forms.variable("A", spaces.linear_map_space(plane, plane))
    F = forms.variable("F", spaces.function_space("X", D, plane))
    p = forms.variable("p", plane)
    composed = forms.compose(calculus.restrict(A, D), F)

    assert passes.expand_applications(forms.apply(composed, p)) == forms.apply(A, forms.apply(F, p))
    with pytest.raises(ValueError, match="domain"):
        forms.apply(A, F)


def test_parent_restriction_preserves_the_order_of_differentiation():
    plane = spaces.euclidean_space(2)
    D = domains.domain("D", 2, plane)
    B = domains.facet("B", D)
    u = forms.variable("u", spaces.function_space("V", D, spaces.euclidean_space()))
    p = forms.variable("p", plane)
    boundary = calculus.restrict(u, B)
    assert boundary == forms.compose(u, calculus.coordinate(B))

    parent_gradient = calculus.restrict(calculus.gradient(u), B)
    assert passes.expand_applications(forms.apply(parent_gradient, p)) == forms.apply(
        calculus.gradient(u), p
    )
    assert passes.apply_gradients(calculus.gradient(boundary)) != parent_gradient

    F = domains.facet("F", D, D)
    plus, minus = geometry.traces(u, F)
    assert plus != minus
    assert calculus.restrict(u, F) not in (plus, minus)


def test_restrict_requires_compatible_domains_and_arguments():
    plane = spaces.euclidean_space(2)
    D = domains.domain("D", 2, plane)
    E = domains.domain("E", 2, plane)
    x = forms.variable("x", plane)
    y = forms.variable("y", plane)
    with pytest.raises(ValueError, match="unrelated"):
        calculus.restrict(calculus.coordinate(D), E)
    with pytest.raises(ValueError, match="argument"):
        calculus.restrict(forms.operator(x @ y, x, y), D)
    with pytest.raises(ValueError, match="coordinates"):
        calculus.restrict(forms.operator(x, x), spaces.euclidean_space(3))


def test_embedded_restriction_retains_the_tangential_gradient():
    plane = spaces.euclidean_space(2)
    edge = domains.domain("edge", 1, plane)
    x = forms.variable("x", plane)
    u = calculus.restrict(forms.operator(x[0] * x[1], x), edge)
    assert isinstance(passes.apply_gradients(calculus.gradient(u)), nodes.Gradient)


@pytest.mark.parametrize("shape", [(), (2,), (2, 3)])
def test_composition_with_identity_recovers_field(shape):
    D = domains.domain("D", 1, spaces.euclidean_space(2))
    values = spaces.euclidean_space(*shape)
    u = forms.variable("u", spaces.function_space("U", D, values))
    x = forms.variable("x", values)
    identity = forms.operator(x, x)
    assert forms.compose(identity, u) is u


def test_restriction_cancels_only_independent_evaluation_on_the_same_domain():
    plane = spaces.euclidean_space(2)
    D = domains.domain("D", 2, plane)
    E = domains.domain("E", 2, plane)
    u = forms.variable("u", spaces.function_space("U", D, spaces.euclidean_space()))
    x = forms.variable("x", plane)
    p = forms.variable("p", plane)
    explicit = forms.operator(forms.apply(u, x), x)

    assert calculus.restrict(explicit, D) is u
    other = calculus.restrict(explicit, E)
    assert other.domain is E
    assert passes.expand_applications(forms.apply(other, p)) == forms.apply(u, p)

    dependent = forms.operator(forms.apply(u * x[0], x), x)
    field = calculus.restrict(dependent, D)
    assert binding.free_variables(field) == (u,)
    assert passes.expand_applications(forms.apply(field, p)) == forms.apply(u, p) * p[0]


def test_composing_with_restricted_map_keeps_its_domain():
    from uflx import tensors

    line = spaces.euclidean_space(1)
    K = domains.domain("K", 1, line)
    t = forms.variable("t", line)
    x = forms.variable("x", spaces.euclidean_space(2))
    z = t[0]
    curve = forms.operator(tensors.tensor((z, z * z)), t)
    product = forms.operator(x[0] * x[1], x)
    F = calculus.restrict(curve, K)

    h = forms.compose(product, F)
    assert h.domain is K and h.argument_spaces == ()
    assert h is calculus.restrict(forms.compose(product, curve), K)
    assert forms.compose(curve, calculus.coordinate(K)) is F

    cubic = calculus.restrict(forms.operator(z * (z * z), t), K)
    assert optimisation.lower_optimised(forms.apply(h, t)) == z * (z * z)
    assert optimisation.lower_optimised(calculus.gradient(h)) == optimisation.lower_optimised(
        calculus.gradient(cubic)
    )


def test_symbolic_and_partial_composition_keep_independent_slots():
    from functools import Placeholder

    plane = spaces.euclidean_space(2)
    K = domains.domain("K", 1, plane)
    F = forms.variable("F", spaces.function_space("X", K, plane))
    x, y = (forms.variable(name, plane) for name in ("x", "y"))
    A = forms.variable("A", spaces.linear_map_space(plane, plane))
    composed = forms.compose(A, F)
    assert composed.domain is K and composed.argument_spaces == ()
    assert passes.expand_applications(forms.apply(composed, x)) == forms.apply(A, forms.apply(F, x))
    assert passes.apply_gradients(calculus.gradient(composed)) == calculus.gradient(composed)

    product = forms.operator(x[0] * y[1], x, y)
    partial = forms.apply(product, Placeholder, y)
    h = forms.compose(partial, F)
    assert h.domain is K and h.argument_spaces == ()
    assert passes.expand_applications(forms.apply(h, x)) == forms.apply(F, x)[0] * y[1]

    independent = forms.compose(product, F, F)
    assert independent.domain is None and independent.argument_spaces == (plane, plane)
    assert passes.expand_applications(forms.apply(independent, x, y)) == (
        forms.apply(F, x)[0] * forms.apply(F, y)[1]
    )


def test_gradient_of_restricted_directional_derivative():
    from uflx.arithmetic import num

    real = spaces.euclidean_space()
    x, y, a = (forms.variable(name, real) for name in ("x", "y", "a"))
    # D(y³)[a] at x is 3ax². Its spatial derivative at x = 2 is 12a.
    body = calculus.directional_derivative(y * y * y, y, a, at=x)
    u = calculus.restrict(forms.operator(body, x), real)
    gradient = calculus.gradient(u)
    value = optimisation.lower_optimised(forms.apply(gradient, num(2)))
    assert value == num(12.0) * a

    # Varying the point commutes with binding the independent coefficient.
    law = forms.operator(u, a)
    assert optimisation.lower_optimised(calculus.gradient(law)) == optimisation.lower_optimised(
        forms.operator(gradient, a)
    )
