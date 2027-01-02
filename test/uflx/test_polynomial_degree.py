# SPDX-License-Identifier: MIT
"""Cartesian polynomial degrees through the public analysis API."""

from math import inf

import pytest

from uflx import arithmetic, calculus, domains, extension, forms, geometry, spaces, tensors
from uflx.analysis import degree


def test_integrand_degrees():
    D = domains.domain("D", 2, spaces.euclidean_space(2))
    V = spaces.function_space("V", D, spaces.euclidean_space())
    u, v = (forms.variable(name, V) for name in "uv")
    x = calculus.coordinate(D)
    du, dv = calculus.gradient(u), calculus.gradient(v)
    dx, dy = (du[i] * dv[i] for i in range(2))
    p = {u: 3, v: 3}
    q = {u: (3, 3), v: (3, 3)}

    assert degree(dx + dy, p) == (4, 4, 4)
    assert degree(dx, q) == (10, 4, 6)
    assert degree(dy, q) == (10, 6, 4)
    assert degree(dx + dy, q) == (10, 6, 6)
    assert degree(du @ dv, q) == (10, 6, 6)
    assert degree(du @ dv, p) == (4, 4, 4)
    assert degree(u * v, p) == (6, 6, 6)
    assert degree(u * v, {u: (2, 4), v: (2, 4)}) == (12, 4, 8)
    assert degree(x[0] * x[0] * x[1], {}) == (3, 2, 1)
    assert degree(u * v, {}) == (inf,) * 3
    assert degree(u / (v + arithmetic.num(1)), p) == (inf,) * 3
    assert degree(u / arithmetic.num(2), p) == (3, 3, 3)
    assert degree(u / arithmetic.num(0), p) == (inf,) * 3
    assert degree(arithmetic.num(0) * (u * v), {}) == (-inf,) * 3
    assert degree(u ** arithmetic.num(2), p) == (6, 6, 6)
    assert degree(arithmetic.logarithm(u), p) == (inf,) * 3
    assert degree(du[0], {u: (0, 3)}) == (-inf,) * 3
    assert degree(tensors.determinant(tensors.tensor((x, x))), {}) == (2, 2, 2)
    assert degree(calculus.gradient(du)[0, 0] * calculus.gradient(dv)[0, 0], p) == (2, 2, 2)


def test_composition_and_change_of_variables():
    K = spaces.euclidean_space(2)
    D = domains.domain("D", 2, K)
    X = calculus.coordinate(K)
    x = calculus.coordinate(D)
    p = x[0] * x[0] * x[1]
    u = forms.variable("u", spaces.function_space("V", D, spaces.euclidean_space()))
    integral = calculus.integral(p, D)

    F = tensors.tensor((X[0] + X[0] * X[0], X[1]))
    assert degree(forms.compose(p, F), {}) == (5, 4, 1)
    assert degree(forms.compose(u, F), {u: 3}) == (6, 6, 3)
    assert degree(forms.compose(u, F), {u: (2, 2)}) == (6, 4, 2)
    assert degree(geometry.change_variables(integral, F).expression, {}) == (inf,) * 3

    L = tensors.tensor((X[0] + X[1], X[1]))
    assert degree(forms.compose(p, L), {}) == (3, 2, 3)
    assert degree(forms.compose(u, L), {u: 3}) == (3, 3, 3)
    assert degree(forms.compose(u, L), {u: (2, 2)}) == (4, 2, 4)
    assert degree(geometry.change_variables(integral, L).expression, {}) == (3, 2, 3)


def test_degree_on_a_parametrised_curve():
    plane = spaces.euclidean_space(2)
    D = domains.domain("D", 2, plane)
    u = forms.variable("u", spaces.function_space("V", D, spaces.euclidean_space()))
    t = calculus.coordinate(spaces.euclidean_space(1))[0]
    curve = tensors.tensor((t, t * t))

    assert degree(forms.compose(u, curve), {u: 3}) == (6, 6)
    assert degree(forms.compose(u, curve), {u: (2, 3)}) == (8, 8)


def test_degree_of_deep_sum():
    x = calculus.coordinate(spaces.euclidean_space(2))
    term = x[0] * x[1]
    value = term
    for _ in range(1200):
        value = value + term

    assert degree(value, {}) == (2, 1, 1)


def test_invalid_degree_bounds():
    D = domains.domain("D", 2, spaces.euclidean_space(2))
    u = forms.variable("u", spaces.function_space("V", D, spaces.euclidean_space()))
    for invalid in (-1, (2,), (1, -1), True):
        with pytest.raises(ValueError, match="nonnegative"):
            degree(u, {u: invalid})


def test_degree_infers_ambient_dimension():
    curve = domains.domain("curve", 1, spaces.euclidean_space(3))
    x = calculus.coordinate(curve)
    assert degree(x[2], {}) == (1, 0, 0, 1)
    assert degree(arithmetic.num(2), {}) == (0,)


def test_nested_integrals():
    A, B, C = (domains.domain(name, 1, spaces.euclidean_space(1)) for name in "ABC")
    x = calculus.coordinate((A, B, C))
    f = x[0] ** arithmetic.num(2) * x[1] ** arithmetic.num(3) * x[2]
    g = calculus.integral(f, B)
    h = calculus.integral(g, A)

    assert degree(f, {}) == (6, 2, 3, 1)
    assert degree(g, {}) == (3, 2, 1)
    assert degree(h, {}) == (1, 1)
    assert degree(calculus.integral(h, C), {}) == (0,)
    assert degree(calculus.integral(f, (A, B, C)), {}) == (0,)


def test_integral_of_grouped_factor():
    A, B, C = (domains.domain(name, 1, spaces.euclidean_space(1)) for name in "ABC")
    D = (A, (B, C))
    x = calculus.coordinate(D)
    u = forms.variable("u", spaces.function_space("V", D, spaces.euclidean_space()))
    assert degree(calculus.integral(u, (B, C)), {u: 3}) == (3, 3)
    assert degree(calculus.integral(u, (B, C)), {u: (2, 4, 6)}) == (2, 2)
    assert degree(calculus.integral(arithmetic.logarithm(x[1]) * x[0], (B, C)), {}) == (1, 1)


def test_integral_as_constant():
    D = domains.domain("D", 2, spaces.euclidean_space(2))
    x = calculus.coordinate(D)
    u = forms.variable("u", spaces.function_space("V", D, spaces.euclidean_space()))
    mass = calculus.integral(u, D)

    assert degree(mass, {}) == (0,)
    assert degree(x[0] / mass, {}) == (1, 1, 0)
    assert degree(calculus.integral(arithmetic.num(0), D), {}) == (-inf,)
    assert degree(calculus.integral(calculus.coordinate(D.ambient), D), {}) == (0,)


def test_directional_nonpolynomial_bounds():
    x = calculus.coordinate(spaces.euclidean_space(2))
    f = arithmetic.logarithm(x[0])
    assert degree(f, {}) == (inf, inf, 0)
    assert degree(f * x[1] ** arithmetic.num(2), {}) == (inf, inf, 2)
    assert degree(x[1] / x[0], {}) == (inf, inf, 1)
    assert degree(x[0] ** x[1], {}) == (inf, inf, inf)
    assert degree(f ** arithmetic.num(0), {}) == (0, 0, 0)
    assert degree(calculus.gradient(f)[1], {}) == (-inf,) * 3
    assert degree(calculus.gradient(f)[1] * f, {}) == (-inf,) * 3


def test_composition_with_nonpolynomial_component():
    plane = spaces.euclidean_space(2)
    D = domains.domain("D", 2, plane)
    u = forms.variable("u", spaces.function_space("V", D, spaces.euclidean_space()))
    x = calculus.coordinate(plane)
    point = tensors.tensor((arithmetic.logarithm(x[0]), x[1]))
    f = forms.compose(u, point)
    assert degree(f, {u: 0}) == (0, 0, 0)
    assert degree(f, {u: (0, 2)}) == (2, 0, 2)
    assert degree(f, {u: 2}) == (inf, inf, 2)


def test_degree_of_restricted_operators():
    plane = spaces.euclidean_space(2)
    D = domains.domain("D", 2, plane)
    z = forms.variable("z", plane)
    p = forms.operator(z[0] ** arithmetic.num(2) + z[0] * z[1], z)
    assert degree(calculus.restrict(p, D), {}) == (2, 2, 1)

    A = forms.variable("A", spaces.linear_map_space(plane, plane))
    op = forms.operator(forms.apply(A, z), z)
    assert degree(calculus.restrict(op, D), {}) == (inf,) * 3


def test_pointwise_extension_linear_groups():
    class WeightedSum(extension.AbstractExpression):
        identifier = "test.DegreeWeightedSum"
        is_pointwise = True
        weight: extension.AbstractExpression = extension.value()
        first: extension.AbstractExpression = extension.value()
        second: extension.AbstractExpression = extension.value()
        linear_in = ((weight,), (first, second))
        domain = property(extension.common_operand_domain)
        value_shape = ()
        scalar_type = "real"

    x = calculus.coordinate(spaces.euclidean_space(2))
    f = WeightedSum(x[0], x[0] * x[0], x[1])
    assert degree(f, {}) == (3, 3, 1)


def test_pointwise_extension_fixed_operand():
    class Scale(extension.AbstractExpression):
        identifier = "test.DegreeScale"
        is_pointwise = True
        parameter: extension.AbstractExpression = extension.value()
        argument: extension.AbstractExpression = extension.value()
        linear_in = ((argument,),)
        domain = property(extension.common_operand_domain)
        value_shape = ()
        scalar_type = "real"

    x = calculus.coordinate(spaces.euclidean_space(2))
    assert degree(Scale(x[0], x[1]), {}) == (inf, inf, 1)
    assert degree(Scale(arithmetic.num(1), x[1]), {}) == (1, 0, 1)


def test_pointwise_extension_without_operands():
    class Opaque(extension.AbstractExpression):
        identifier = "test.DegreeOpaque"
        is_pointwise = True
        domain = spaces.euclidean_space(2)
        value_shape = ()
        scalar_type = "real"

    assert degree(Opaque(), {}) == (inf,) * 3


def test_conditional_degree():
    x = calculus.coordinate(spaces.euclidean_space(2))
    test = arithmetic.less_than(x[0], arithmetic.num(0))
    assert degree(arithmetic.conditional(test, x[1], x[1] * x[1]), {}) == (inf, inf, 2)
    assert degree(arithmetic.conditional(arithmetic.boolean(True), x[0], x[1]), {}) == (1, 1, 1)


def test_degree_of_constant_nonlinear_expression():
    c = forms.variable("c", spaces.euclidean_space())
    assert degree(arithmetic.logarithm(c), {}) == (0,)
    assert degree(arithmetic.square_root(c), {}) == (0,)


def test_negative_power_preserves_constant_directions():
    x = calculus.coordinate(spaces.euclidean_space(2))
    assert degree(x[1] ** arithmetic.num(-1), {}) == (inf, 0, inf)


def test_degree_of_determinant():
    D = spaces.euclidean_space(2)
    V = spaces.function_space("V", D, spaces.euclidean_space(2, 2))
    A = forms.variable("A", V)
    assert degree(tensors.determinant(A), {A: 3}) == (6, 6, 6)
    x = calculus.coordinate(D)
    row = tensors.tensor((x[0], x[0] * x[0]))
    assert degree(tensors.determinant(tensors.tensor((row, x))), {}) == (3, 3, 1)


def test_scalar_coordinate():
    x = calculus.coordinate(spaces.euclidean_space())
    assert degree(x * x, {}) == (2, 2)
    assert degree(calculus.gradient(x * x), {}) == (1, 1)


def test_zero_argument_of_linear_map():
    R = spaces.euclidean_space()
    A = forms.variable("A", spaces.linear_map_space(R, R))
    assert degree(forms.apply(A, arithmetic.num(0)), {}) == (-inf,)
