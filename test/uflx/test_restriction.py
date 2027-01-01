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
