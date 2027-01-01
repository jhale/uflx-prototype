"""Application of fields at points and along coordinate expressions."""

import pytest

from uflx import binding, calculus, domains, forms, geometry, optimisation, passes, spaces, tensors
from uflx.arithmetic import num


def test_sample_composition_and_substitution():
    plane = spaces.euclidean_space(2)
    D = domains.domain("D", 2, plane)
    u = forms.variable("u", spaces.function_space("V", D, spaces.euclidean_space()))
    b = forms.variable("b", plane)
    z = forms.variable("z", plane)
    F = forms.operator(tensors.tensor((z[0] + z[0] * z[0], z[1])), z)

    sample = forms.apply(u, b)
    assert sample is calculus.evaluate_at(u, b)
    composed = forms.apply(forms.compose(u, F), b)
    position = passes.expand_applications(forms.apply(F, b))
    assert passes.expand_applications(composed) is calculus.evaluate_at(u, position)

    constant = binding.replace(sample, {u: num(1)})
    assert constant.expression.mapping.target == D
    assert constant.expression.expression == num(1)
    assert geometry.pull_back(u, b, source=plane).domain == plane
    assert sample.domain is None

    optimisation.check_multilinear(forms.operator(sample, u))
    with pytest.raises(ValueError, match="evaluation point"):
        optimisation.check_multilinear(forms.operator(sample * b[0], b))


def test_moving_point_derivative():
    plane = spaces.euclidean_space(2)
    x = calculus.coordinate(plane)
    b = forms.variable("b", plane)
    h = forms.variable("h", plane)
    sample = forms.apply(x[0] * x[0], b)

    derivative = calculus.directional_derivative(sample, b, h)
    expected = calculus.integral(h[0] * b[0] + b[0] * h[0], spaces.euclidean_space(0))
    assert passes.lower(derivative) == passes.lower(expected)


def test_curved_change_of_variables():
    K = spaces.euclidean_space(2)
    D = domains.domain("D", 2, K)
    X = calculus.coordinate(K)
    x = tensors.tensor((X[0] + X[0] * X[0], X[1]))
    f = calculus.coordinate(D)[0]

    assert passes.lower(forms.apply(f, x)) == passes.lower(x[0])
    transformed = geometry.change_variables(calculus.integral(f, D), x)
    expected = calculus.integral(x[0] * abs(tensors.determinant(calculus.gradient(x))), K)
    assert passes.lower(transformed) == passes.lower(expected)

    line = spaces.euclidean_space(1)
    with pytest.raises(ValueError, match="dimensions"):
        geometry.change_variables(calculus.integral(f, D), calculus.coordinate(line))
