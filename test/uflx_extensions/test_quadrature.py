# SPDX-License-Identifier: MIT
"""Integration as an ordinary higher-order form argument."""

import pytest

from uflx import arithmetic, calculus, forms, geometry, optimisation, passes, tensors
from uflx_extensions import literals, quadrature, runtime_arrays


def test_poisson_integration_slot():
    D = geometry.domain("Ω", 2, 2)
    V = forms.function_space("V", D, ())
    v, u = forms.function(V, "v"), forms.function(V, "u")
    W = forms.function_space("W", D, ())
    dx = forms.function(forms.dual_space(W), "dx")
    f = calculus.gradient(v) @ calculus.gradient(u)
    a = forms.form(forms.partial(dx, f), dx, v, u)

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
    assert passes.expand_applications(forms.partial(a, I)) == exact
    assert passes.expand_applications(forms.partial(a, Q)) == sampled
    assert quadrature.apply_quadrature(exact, Q) == sampled
    assert quadrature.apply_quadrature(sampled, Q) == sampled
    assert quadrature.apply_quadrature(calculus.integral(f, D), points, w) == total

    du = calculus.gradient(u)
    energy = forms.form(forms.partial(dx, arithmetic.num(0.5) * (du @ du)), dx)
    for measure in (I, Q):
        potential = passes.expand_applications(forms.partial(energy, measure))
        variation = calculus.directional_derivative(potential, u, v)
        pairing = forms.partial(a, measure, v, u)
        assert optimisation.lower_optimised(variation) == optimisation.lower_optimised(pairing)


def test_constant_integrand_still_checks_the_domain():
    D = geometry.domain("D", 1, 1)
    E = geometry.domain("E", 1, 1)
    W = forms.function_space("W", D, ())
    dx = forms.function(forms.dual_space(W), "dx")
    one = arithmetic.num(1)
    volume = forms.form(forms.partial(dx, one), dx)
    q = tensors.index("q")
    points = geometry.domain_map(forms.value_space((0,)), literals.table([[0.5]])[q], E)
    g = forms.function(forms.function_space("W", E, ()), "g")
    Q = forms.form(tensors.index_sum(calculus.evaluate_at(g, points), q), g)

    with pytest.raises(ValueError, match="argument spaces"):
        forms.partial(volume, Q)

    with pytest.raises(ValueError, match="integration domain"):
        quadrature.apply_quadrature(calculus.integral(one, D), Q)

    with pytest.raises(ValueError, match="integration domain"):
        quadrature.apply_quadrature(calculus.integral(one, D), points, [1.0])

    with pytest.raises(ValueError, match="reference cell"):
        quadrature.apply_quadrature(forms.form(calculus.integral(one, D)), ([[0.5]], [1.0]))


def test_runtime_quadrature_binds_only_its_own_index():
    D = geometry.domain("Ω", 2, 2)
    n = runtime_arrays.runtime_extent("n")
    rows = forms.function(forms.value_space((n, 2)), "rows")
    weights = forms.function(forms.value_space((n,)), "weights")
    q = tensors.index("q")
    points = geometry.domain_map(forms.value_space((0,)), rows[q], D)
    g = forms.function(forms.function_space("W", D, ()), "g")
    Q = forms.form(tensors.index_sum(weights[q] * calculus.evaluate_at(g, points), q), g)
    assert set(Q.free_functions) == {rows, weights}
    assert Q.free_indices == ()

    # The free q has a different extent from the bound q in the functional.
    c = forms.function(forms.value_space((3,)), "c")
    f = c[q] * calculus.coordinate(D)[0]
    result = passes.expand_applications(forms.partial(Q, f))
    assert result.free_indices == ((q, 3),)
    assert result.extents == (n,)
    assert quadrature.apply_quadrature(calculus.integral(f, D), Q) == result

    with pytest.raises(ValueError, match="point index"):
        quadrature.apply_quadrature(calculus.integral(g, D), points, [1.0])


def test_quadrature_requires_one_index_on_a_point_map():
    D = geometry.domain("D", 1, 1)
    point = forms.value_space((0,))
    rows = literals.table([[0.25], [0.75]])
    q = tensors.index("q")

    a = calculus.integral(arithmetic.num(1), D)

    with pytest.raises(ValueError, match="one free row index"):
        quadrature.apply_quadrature(a, geometry.domain_map(point, rows[0], D), [1.0])

    with pytest.raises(ValueError, match="singleton"):
        line = forms.value_space((1,))
        quadrature.apply_quadrature(a, geometry.domain_map(line, rows[q], D), [0.5, 0.5])


def test_reject_nonlinear_integration():
    D = geometry.domain("Ω", 1, 1)
    g = forms.function(forms.function_space("W", D, ()), "g")
    nonlinear = forms.form(calculus.integral(g * g, D), g)
    with pytest.raises(ValueError, match="multilinearity"):
        quadrature.apply_quadrature(calculus.integral(g, D), nonlinear)
