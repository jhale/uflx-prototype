"""Change of variables along a single spatial map."""

import pytest

from uflx import algorithms, calculus, domains, forms, geometry, nodes, spaces, tensors
from uflx.arithmetic import num, square_root


def test_poisson_on_named_domains():
    plane = spaces.euclidean_space(2)
    K = domains.domain("K", 2, plane)
    D = domains.domain("D", 2, plane)
    F = forms.variable("F", spaces.function_space("X", K, plane))
    V = spaces.function_space("V", D, spaces.euclidean_space())
    u, v = forms.variable("u", V), forms.variable("v", V)
    energy = calculus.gradient(u) @ calculus.gradient(v)
    a = forms.operator(calculus.integral(energy, D), v, u)

    changed = geometry.change_variables(a, F)

    scale = abs(tensors.determinant(calculus.gradient(F)))
    expected = calculus.integral(forms.compose(energy, F) * scale, K)
    assert changed == forms.operator(expected, v, u)
    assert any(
        isinstance(node, nodes.Application) and node.point == F for node in algorithms.walk(changed)
    )


def test_average_on_embedded_curve():
    K = domains.domain("K", 1, spaces.euclidean_space(1))
    plane = spaces.euclidean_space(2)
    D = domains.domain("D", 1, plane)
    F = forms.variable("F", spaces.function_space("X", K, plane))
    f = calculus.coordinate(D)[0]
    length = calculus.integral(num(1), D)
    average = calculus.integral(f / length, D)

    J = calculus.gradient(F)
    scale = square_root(tensors.determinant(tensors.transpose(J) @ J))
    transformed_length = calculus.integral(num(1) * scale, K)
    assert geometry.change_variables(length, F) == transformed_length
    expected = forms.compose(f / transformed_length, F) * scale
    assert geometry.change_variables(average, F) == calculus.integral(expected, K)


def test_parameter_domain_and_coordinate_shape():
    plane = spaces.euclidean_space(2)
    D = domains.domain("D", 1, plane)
    length = calculus.integral(num(1), D)

    with pytest.raises(ValueError, match="full-dimensional"):
        geometry.change_variables(length, calculus.coordinate(D))

    with pytest.raises(ValueError, match="invalid coordinate"):
        geometry.change_variables(length, calculus.coordinate(spaces.euclidean_space(1)))
