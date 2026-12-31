# SPDX-License-Identifier: MIT
"""Integration as an ordinary higher-order form argument."""

import pytest

from uflx import arithmetic, calculus, domains, forms, geometry, optimisation, passes, tensors
from uflx_extensions import literals, quadrature, runtime_arrays


def test_quadrature_is_weighted_point_evaluation():
    D = domains.domain("D", 1, 1)
    rows = literals.table([[0.25], [0.75]])
    weights = literals.table([0.3, 0.7])
    W = forms.function_space("W", D, forms.value_space())
    Q = quadrature.discrete_integral(forms.dual_space(W), (rows, weights))
    assert Q.argument_spaces == (W,)
    g = forms.function(W, "g")

    q = tensors.index("q")
    values = tensors.component_tensor(calculus.evaluate_at(g, rows[q]), q)
    S = forms.form(values, g)
    optimisation.check_multilinear(S)
    assert S.value_shape == (2,)

    weighted = forms.form(weights @ forms.partial(S, g), g)
    assert optimisation.lower_optimised(weighted) == optimisation.lower_optimised(Q)


def test_rule_respects_the_declared_integrand_space():
    D = domains.domain("D", 1, 1)
    W = forms.function_space("W", D, forms.value_space())
    V = forms.function_space("V", D, forms.value_space())
    dx = forms.function(forms.dual_space(W), "dx")
    volume = forms.form(forms.partial(dx, arithmetic.num(1)), dx)
    rule = ([[0.5]], [1.0])

    Q = quadrature.discrete_integral(dx.space, rule)
    assert Q.argument_spaces == dx.argument_spaces == (W,)
    assert passes.expand_applications(forms.partial(volume, Q)) == passes.expand_applications(
        forms.partial(Q, arithmetic.num(1))
    )

    g = forms.function(W, "g")
    I = forms.form(calculus.integral(g, D), g)
    exact = calculus.integral(arithmetic.num(1), D)
    assert forms.form(exact).free_functions == ()
    assert passes.expand_applications(forms.partial(volume, I)) is exact

    other = quadrature.discrete_integral(forms.dual_space(V), rule)
    with pytest.raises(ValueError, match="argument spaces"):
        forms.partial(volume, other)

    with pytest.raises(TypeError, match="dual space"):
        quadrature.discrete_integral(W, rule)


def test_rule_requires_real_scalar_fields():
    D = domains.domain("D", 1, 1)
    W = forms.function_space("W", D, forms.value_space())
    vector = forms.function_space("U", D, forms.value_space((2,)))
    complex_field = forms.function_space("Z", D, forms.value_space((), scalar_type="complex"))

    for space in (vector, complex_field, (W, W), forms.value_space()):
        with pytest.raises(ValueError, match="real scalar fields"):
            quadrature.discrete_integral(forms.dual_space(space), ([[0.5]], [1.0]))


def test_poisson_integration_slot():
    D = domains.domain("Ω", 2, 2)
    V = forms.function_space("V", D, forms.value_space())
    v, u = forms.function(V, "v"), forms.function(V, "u")
    W = forms.function_space("W", D, forms.value_space())
    dx = forms.function(forms.dual_space(W), "dx")
    f = calculus.gradient(v) @ calculus.gradient(u)
    a = forms.form(forms.partial(dx, f), dx, v, u)
    optimisation.check_multilinear(a)

    q = tensors.index("q")
    rows = literals.table([[0.25, 0.25], [0.75, 0.75]])
    points = geometry.domain_map(forms.value_space((0,)), rows[q], D)
    w = literals.table([0.5, 0.5])
    g = forms.function(W, "g")
    I = forms.form(calculus.integral(g, D), g)
    Q = forms.form(tensors.index_sum(w[q] * calculus.evaluate_at(g, points), q), g)
    assert I.argument_spaces == Q.argument_spaces == dx.argument_spaces

    exact = forms.form(calculus.integral(f, D), v, u)
    samples = calculus.evaluate_at(f, points)
    total = tensors.index_sum(w[q] * samples, q)
    sampled = forms.form(total, v, u)
    optimisation.check_multilinear(exact)
    assert passes.expand_applications(exact) is exact
    assert passes.expand_applications(forms.partial(a, I)) == exact
    assert passes.expand_applications(forms.partial(a, Q)) == sampled
    assert quadrature.apply_quadrature(exact, Q) == sampled
    assert quadrature.apply_quadrature(exact, dx) == forms.form(forms.partial(dx, f), v, u)
    assert quadrature.apply_quadrature(sampled, Q) == sampled
    rule = quadrature.discrete_integral(dx.space, (points, w))
    assert rule == Q
    assert quadrature.apply_quadrature(calculus.integral(f, D), rule) == total

    du = calculus.gradient(u)
    energy = forms.form(forms.partial(dx, arithmetic.num(0.5) * (du @ du)), dx)
    for measure in (I, Q):
        potential = passes.expand_applications(forms.partial(energy, measure))
        variation = calculus.directional_derivative(potential, u, v)
        pairing = forms.partial(a, measure, v, u)
        assert optimisation.lower_optimised(variation) == optimisation.lower_optimised(pairing)


def test_nonlinear_measure_and_its_variation():
    F = domains.domain("F", 1, 2)
    W = forms.function_space("W", F, forms.value_space())
    v, u = (forms.function(W, name) for name in "vu")
    ds, dt = (forms.function(forms.dual_space(W), name) for name in ("ds", "dt"))
    one = arithmetic.num(1)
    length = forms.partial(ds, one)
    f = v * u / length
    body = forms.partial(ds, f)
    a = forms.form(body, ds, v, u)

    with pytest.raises(ValueError, match="Nonlinear argument in Division"):
        optimisation.check_multilinear(a)

    optimisation.check_multilinear(forms.form(body, v, u))
    variation = passes.apply_derivatives(calculus.directional_derivative(body, ds, dt))
    change = -(f * forms.partial(dt, one)) / length
    expected = forms.partial(dt, f) + forms.partial(ds, change)
    assert optimisation.simplify(variation) == optimisation.simplify(expected)
    optimisation.check_multilinear(forms.form(variation, dt, v, u))


def test_constant_integrand_still_checks_the_domain():
    D = domains.domain("D", 1, 1)
    E = domains.domain("E", 1, 1)
    W = forms.function_space("W", D, forms.value_space())
    dx = forms.function(forms.dual_space(W), "dx")
    one = arithmetic.num(1)
    volume = forms.form(forms.partial(dx, one), dx)
    q = tensors.index("q")
    points = geometry.domain_map(forms.value_space((0,)), literals.table([[0.5]])[q], E)
    g = forms.function(forms.function_space("W", E, forms.value_space()), "g")
    Q = forms.form(tensors.index_sum(calculus.evaluate_at(g, points), q), g)

    with pytest.raises(ValueError, match="argument spaces"):
        forms.partial(volume, Q)

    with pytest.raises(ValueError, match="integration domain"):
        quadrature.apply_quadrature(calculus.integral(one, D), Q)

    with pytest.raises(ValueError, match="integration domain"):
        quadrature.apply_quadrature(calculus.integral(one, E), dx)

    with pytest.raises(ValueError, match="integration domain"):
        quadrature.discrete_integral(dx.space, (points, [1.0]))

    with pytest.raises(TypeError, match="UFLx form"):
        quadrature.apply_quadrature(forms.form(calculus.integral(one, D)), ([[0.5]], [1.0]))


def test_runtime_quadrature_binds_only_its_own_index():
    D = domains.domain("Ω", 2, 2)
    n = runtime_arrays.runtime_extent("n")
    rows = forms.function(forms.value_space((n, 2)), "rows")
    weights = forms.function(forms.value_space((n,)), "weights")
    q = tensors.index("q")
    points = geometry.domain_map(forms.value_space((0,)), rows[q], D)
    W = forms.function_space("W", D, forms.value_space())
    W_star = forms.dual_space(W)
    g = forms.function(W, "g")
    Q = forms.form(tensors.index_sum(weights[q] * calculus.evaluate_at(g, points), q), g)
    rule = quadrature.discrete_integral(W_star, (rows, weights))
    assert rule.opened.body.extents == (n,)
    assert set(Q.free_functions) == {rows, weights}
    assert Q.free_indices == ()

    # The free q has a different extent from the bound q in the functional.
    c = forms.function(forms.value_space((3,)), "c")
    f = c[q] * calculus.coordinate(D)[0]
    result = passes.expand_applications(forms.partial(Q, f))
    assert result.free_indices == ((q, 3),)
    assert result.extents == (n,)
    assert quadrature.apply_quadrature(calculus.integral(f, D), Q) == result
    assert quadrature.apply_quadrature(calculus.integral(f, D), rule) == result

    with pytest.raises(ValueError, match="point index"):
        quadrature.discrete_integral(W_star, (points, [1.0]))


def test_quadrature_requires_one_index_on_a_point_map():
    D = domains.domain("D", 1, 1)
    W_star = forms.dual_space(forms.function_space("W", D, forms.value_space()))
    point = forms.value_space((0,))
    rows = literals.table([[0.25], [0.75]])
    q = tensors.index("q")

    with pytest.raises(ValueError, match="one free row index"):
        quadrature.discrete_integral(W_star, (geometry.domain_map(point, rows[0], D), [1.0]))

    with pytest.raises(ValueError, match="singleton"):
        line = forms.value_space((1,))
        quadrature.discrete_integral(W_star, (geometry.domain_map(line, rows[q], D), [0.5, 0.5]))


def test_reject_nonlinear_integration():
    D = domains.domain("Ω", 1, 1)
    g = forms.function(forms.function_space("W", D, forms.value_space()), "g")
    nonlinear = forms.form(calculus.integral(g * g, D), g)
    with pytest.raises(ValueError, match="multilinearity"):
        quadrature.apply_quadrature(calculus.integral(g, D), nonlinear)
