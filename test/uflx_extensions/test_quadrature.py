# SPDX-License-Identifier: MIT
"""Integration as an ordinary higher-order form argument."""

import pytest

from uflx import (
    arithmetic,
    calculus,
    domains,
    forms,
    geometry,
    optimisation,
    passes,
    spaces,
    tensors,
)
from uflx_extensions import literals, quadrature, runtime_arrays


def test_quadrature_is_weighted_point_evaluation():
    D = domains.domain("D", 1, spaces.euclidean_space(1))
    rows = literals.table([[0.25], [0.75]])
    weights = literals.table([0.3, 0.7])
    W = spaces.function_space("W", D, spaces.euclidean_space())
    Q = quadrature.discrete_integral(spaces.dual_space(W), (rows, weights))
    assert Q.argument_spaces == (W,)
    g = forms.variable("g", W)

    q = tensors.index("q")
    values = tensors.component_tensor(calculus.evaluate_at(g, rows[q]), q)
    S = forms.operator(values, g)
    optimisation.check_multilinear(S)
    assert S.value_shape == (2,)

    weighted = forms.operator(weights @ forms.apply(S, g), g)
    assert optimisation.lower_optimised(weighted) == optimisation.lower_optimised(Q)


def test_rule_respects_the_declared_integrand_space():
    D = domains.domain("D", 1, spaces.euclidean_space(1))
    W = spaces.function_space("W", D, spaces.euclidean_space())
    V = spaces.function_space("V", D, spaces.euclidean_space())
    dx = forms.variable("dx", spaces.dual_space(W))
    volume = forms.operator(forms.apply(dx, arithmetic.num(1)), dx)
    rule = ([[0.5]], [1.0])

    Q = quadrature.discrete_integral(dx.space, rule)
    assert Q.argument_spaces == dx.argument_spaces == (W,)
    assert passes.expand_applications(forms.apply(volume, Q)) == passes.expand_applications(
        forms.apply(Q, arithmetic.num(1))
    )

    g = forms.variable("g", W)
    I = forms.operator(calculus.integral(g, D), g)
    exact = calculus.integral(arithmetic.num(1), D)
    assert forms.operator(exact).free_variables == ()
    assert passes.expand_applications(forms.apply(volume, I)) is exact

    other = quadrature.discrete_integral(spaces.dual_space(V), rule)
    with pytest.raises(ValueError, match="argument spaces"):
        forms.apply(volume, other)

    with pytest.raises(TypeError, match="dual space"):
        quadrature.discrete_integral(W, rule)


def test_rule_requires_real_scalar_fields():
    D = domains.domain("D", 1, spaces.euclidean_space(1))
    W = spaces.function_space("W", D, spaces.euclidean_space())
    vector = spaces.function_space("U", D, spaces.euclidean_space(2))
    complex_field = spaces.function_space("Z", D, spaces.euclidean_space(scalar_type="complex"))

    for space in (vector, complex_field, (W, W), spaces.euclidean_space()):
        with pytest.raises(ValueError, match="real scalar fields"):
            quadrature.discrete_integral(spaces.dual_space(space), ([[0.5]], [1.0]))


def test_poisson_integration_slot():
    D = domains.domain("Ω", 2, spaces.euclidean_space(2))
    V = spaces.function_space("V", D, spaces.euclidean_space())
    v, u = forms.variable("v", V), forms.variable("u", V)
    W = spaces.function_space("W", D, spaces.euclidean_space())
    dx = forms.variable("dx", spaces.dual_space(W))
    f = calculus.gradient(v) @ calculus.gradient(u)
    a = forms.operator(forms.apply(dx, f), dx, v, u)
    optimisation.check_multilinear(a)

    q = tensors.index("q")
    rows = literals.table([[0.25, 0.25], [0.75, 0.75]])
    points = geometry.Coordinates(spaces.euclidean_space(0), rows[q], D)
    w = literals.table([0.5, 0.5])
    g = forms.variable("g", W)
    I = forms.operator(calculus.integral(g, D), g)
    Q = forms.operator(tensors.index_sum(w[q] * calculus.evaluate_at(g, points), q), g)
    assert I.argument_spaces == Q.argument_spaces == dx.argument_spaces

    exact = forms.operator(calculus.integral(f, D), v, u)
    samples = forms.apply(calculus.gradient(v), rows[q]) @ forms.apply(
        calculus.gradient(u), rows[q]
    )
    total = tensors.index_sum(w[q] * samples, q)
    sampled = forms.operator(total, v, u)
    optimisation.check_multilinear(exact)
    assert passes.expand_applications(exact) is exact
    assert passes.expand_applications(forms.apply(a, I)) == exact
    assert passes.expand_applications(forms.apply(a, Q)) == sampled
    assert quadrature.apply_quadrature(exact, Q) == sampled
    assert quadrature.apply_quadrature(exact, dx) == forms.operator(forms.apply(dx, f), v, u)
    assert quadrature.apply_quadrature(sampled, Q) == sampled
    rule = quadrature.discrete_integral(dx.space, (points, w))
    assert rule == Q
    assert quadrature.apply_quadrature(calculus.integral(f, D), rule) == total

    du = calculus.gradient(u)
    energy = forms.operator(forms.apply(dx, arithmetic.num(0.5) * (du @ du)), dx)
    for measure in (I, Q):
        potential = passes.expand_applications(forms.apply(energy, measure))
        variation = calculus.directional_derivative(potential, u, v)
        pairing = forms.apply(a, measure, v, u)
        assert optimisation.lower_optimised(variation) == optimisation.lower_optimised(pairing)


def test_nonlinear_measure_and_its_variation():
    F = domains.domain("F", 1, spaces.euclidean_space(2))
    W = spaces.function_space("W", F, spaces.euclidean_space())
    v, u = (forms.variable(name, W) for name in "vu")
    ds, dt = (forms.variable(name, spaces.dual_space(W)) for name in ("ds", "dt"))
    one = arithmetic.num(1)
    length = forms.apply(ds, one)
    f = v * u / length
    body = forms.apply(ds, f)
    a = forms.operator(body, ds, v, u)

    with pytest.raises(ValueError, match="Nonlinear argument in Division"):
        optimisation.check_multilinear(a)

    optimisation.check_multilinear(forms.operator(body, v, u))
    variation = passes.apply_derivatives(calculus.directional_derivative(body, ds, dt))
    change = -(f * forms.apply(dt, one)) / length
    expected = forms.apply(dt, f) + forms.apply(ds, change)
    assert optimisation.simplify(variation) == optimisation.simplify(expected)
    optimisation.check_multilinear(forms.operator(variation, dt, v, u))


def test_constant_integrand_still_checks_the_domain():
    D = domains.domain("D", 1, spaces.euclidean_space(1))
    E = domains.domain("E", 1, spaces.euclidean_space(1))
    W = spaces.function_space("W", D, spaces.euclidean_space())
    dx = forms.variable("dx", spaces.dual_space(W))
    one = arithmetic.num(1)
    volume = forms.operator(forms.apply(dx, one), dx)
    q = tensors.index("q")
    points = geometry.Coordinates(spaces.euclidean_space(0), literals.table([[0.5]])[q], E)
    g = forms.variable("g", spaces.function_space("W", E, spaces.euclidean_space()))
    Q = forms.operator(tensors.index_sum(calculus.evaluate_at(g, points), q), g)

    with pytest.raises(ValueError, match="argument spaces"):
        forms.apply(volume, Q)

    with pytest.raises(ValueError, match="integration domain"):
        quadrature.apply_quadrature(calculus.integral(one, D), Q)

    with pytest.raises(ValueError, match="integration domain"):
        quadrature.apply_quadrature(calculus.integral(one, E), dx)

    with pytest.raises(ValueError, match="integration domain"):
        quadrature.discrete_integral(dx.space, (points, [1.0]))

    with pytest.raises(TypeError, match="UFLx operator"):
        quadrature.apply_quadrature(forms.operator(calculus.integral(one, D)), ([[0.5]], [1.0]))


def test_runtime_quadrature_binds_only_its_own_index():
    D = domains.domain("Ω", 2, spaces.euclidean_space(2))
    n = runtime_arrays.runtime_extent("n")
    rows = forms.variable("rows", spaces.euclidean_space(n, 2))
    weights = forms.variable("weights", spaces.euclidean_space(n))
    q = tensors.index("q")
    points = geometry.Coordinates(spaces.euclidean_space(0), rows[q], D)
    W = spaces.function_space("W", D, spaces.euclidean_space())
    W_star = spaces.dual_space(W)
    g = forms.variable("g", W)
    Q = forms.operator(tensors.index_sum(weights[q] * calculus.evaluate_at(g, points), q), g)
    rule = quadrature.discrete_integral(W_star, (rows, weights))
    assert rule.opened.body.extents == (n,)
    assert set(Q.free_variables) == {rows, weights}
    assert Q.free_indices == ()

    # The free q has a different extent from the bound q in the functional.
    c = forms.variable("c", spaces.euclidean_space(3))
    f = c[q] * calculus.coordinate(D)[0]
    result = passes.expand_applications(forms.apply(Q, f))
    assert result.free_indices == ((q, 3),)
    assert result.extents == (n,)
    assert quadrature.apply_quadrature(calculus.integral(f, D), Q) == result
    assert quadrature.apply_quadrature(calculus.integral(f, D), rule) == result

    with pytest.raises(ValueError, match="point index"):
        quadrature.discrete_integral(W_star, (points, [1.0]))


def test_quadrature_requires_one_index_on_a_point_map():
    D = domains.domain("D", 1, spaces.euclidean_space(1))
    W_star = spaces.dual_space(spaces.function_space("W", D, spaces.euclidean_space()))
    point = spaces.euclidean_space(0)
    rows = literals.table([[0.25], [0.75]])
    q = tensors.index("q")

    with pytest.raises(ValueError, match="one free row index"):
        quadrature.discrete_integral(W_star, (geometry.Coordinates(point, rows[0], D), [1.0]))

    with pytest.raises(ValueError, match="singleton"):
        line = spaces.euclidean_space(1)
        quadrature.discrete_integral(W_star, (geometry.Coordinates(line, rows[q], D), [0.5, 0.5]))


def test_reject_nonlinear_integration():
    D = domains.domain("Ω", 1, spaces.euclidean_space(1))
    g = forms.variable("g", spaces.function_space("W", D, spaces.euclidean_space()))
    nonlinear = forms.operator(calculus.integral(g * g, D), g)
    with pytest.raises(ValueError, match="multilinearity"):
        quadrature.apply_quadrature(calculus.integral(g, D), nonlinear)


def test_quadrature_requires_scalar_output():
    D = domains.domain("D", 1, spaces.euclidean_space(1))
    W = spaces.function_space("W", D, spaces.euclidean_space())
    for target in (W, spaces.euclidean_space(2)):
        maps = spaces.linear_map_space(W, target)
        Q = forms.variable("Q", maps)

        with pytest.raises(ValueError, match="scalar output"):
            quadrature.discrete_integral(maps, ([[0.5]], [1.0]))

        with pytest.raises(ValueError, match="scalar output"):
            quadrature.apply_quadrature(calculus.integral(forms.variable("g", W), D), Q)
