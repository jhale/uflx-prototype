"""Application of fields at points and along coordinate expressions."""

import pytest

from uflx import (
    algorithms,
    analysis,
    binding,
    calculus,
    domains,
    forms,
    geometry,
    nodes,
    optimisation,
    passes,
    spaces,
    tensors,
)
from uflx._src.linearity import structural_zero
from uflx.arithmetic import num, zero


def test_sample_composition_and_substitution():
    plane = spaces.euclidean_space(2)
    D = domains.domain("D", 2, plane)
    u = forms.variable("u", spaces.function_space("V", D, spaces.euclidean_space()))
    b = forms.variable("b", plane)
    z = forms.variable("z", plane)
    F = forms.operator(tensors.tensor((z[0] + z[0] * z[0], z[1])), z)

    sample = forms.apply(u, b)
    assert isinstance(sample, nodes.Application)
    assert sample.operator is u
    assert sample.arguments == (b,)
    assert sample.argument_spaces == ()
    composed = forms.apply(forms.compose(u, F), b)
    position = passes.expand_applications(forms.apply(F, b))
    assert passes.expand_applications(composed) is forms.apply(u, position)

    constant = binding.replace(sample, {u: num(1)})
    assert passes.expand_applications(constant) is num(1)
    assert forms.apply(u, calculus.coordinate(plane)).domain == plane
    assert sample.domain is None

    analysis.check_multilinear(forms.operator(sample, u))
    with pytest.raises(ValueError, match="evaluation point"):
        analysis.check_multilinear(forms.operator(sample * b[0], b))


def test_zero_field_and_zero_point():
    plane = spaces.euclidean_space(2)
    D = domains.domain("D", 2, plane)
    u = forms.variable("u", spaces.function_space("V", D, spaces.euclidean_space()))
    b = forms.variable("b", plane)

    assert structural_zero(forms.apply(num(0) * u, b))
    assert not structural_zero(forms.apply(u, zero((2,), (), (), "real")))


def test_moving_point_derivative():
    plane = spaces.euclidean_space(2)
    x = calculus.coordinate(plane)
    b = forms.variable("b", plane)
    h = forms.variable("h", plane)
    sample = forms.apply(x[0] * x[0], b)

    derivative = calculus.directional_derivative(sample, b, h)
    expected = h[0] * b[0] + b[0] * h[0]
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


def test_evaluate_field_valued_operator():
    plane = spaces.euclidean_space(2)
    D = domains.domain("D", 2, plane)
    V = spaces.function_space("V", D, spaces.euclidean_space())
    u = forms.variable("u", V)
    p = forms.variable("p", plane)
    A = forms.variable("A", spaces.linear_map_space(V, V))

    field = forms.apply(A, u)
    value = forms.apply(field, p)
    assert value.operator is field
    assert field.arguments == (u,)
    assert field.domain is D
    assert value.domain is None
    assert passes.lower(value) is value

    square = forms.operator(u * u, u)
    square_value = forms.apply(forms.apply(square, u), p)
    sample = forms.apply(u, p)
    assert passes.expand_applications(square_value) is sample * sample


def test_field_and_point_vary_together():
    plane = spaces.euclidean_space(2)
    D = domains.domain("D", 2, plane)
    V = spaces.function_space("V", D, spaces.euclidean_space())
    u, v = (forms.variable(name, V) for name in ("u", "v"))
    p, h = (forms.variable(name, plane) for name in ("p", "h"))
    value = forms.apply(u, p)
    derivative = calculus.directional_derivative(value, (u, p), (v, h))
    expected = forms.apply(v, p) + forms.apply(calculus.gradient(u), p) @ h
    assert passes.lower(derivative) == passes.lower(expected)


def test_indexed_point_under_contraction():
    plane = spaces.euclidean_space(2)
    D = domains.domain("D", 2, plane)
    u = forms.variable("u", spaces.function_space("V", D, plane))
    points = forms.variable("p", spaces.euclidean_space(2, 2))
    i = tensors.index("i")
    norm = tensors.index_sum(u[i] * u[i], i)
    sample = forms.apply(norm, points[i])
    value = forms.apply(u, points[i])
    assert passes.expand_applications(sample) == value @ value
    assert sample.free_indices == ((i, 2),)


def test_point_value_is_spatially_constant():
    plane = spaces.euclidean_space(2)
    D = domains.domain("D", 2, plane)
    u = forms.variable("u", spaces.function_space("V", D, spaces.euclidean_space()))
    p = forms.variable("p", plane)
    sample = forms.apply(u, p)
    result = optimisation.lower_optimised(calculus.gradient(sample, D))
    assert result.domain is D
    assert isinstance(passes.expand_applications(forms.apply(result, p)), nodes.Zero)


def test_spatial_composition_and_evaluation():
    plane = spaces.euclidean_space(2)
    D = domains.domain("D", 2, plane)
    K = domains.domain("K", 2, plane)
    u = forms.variable("u", spaces.function_space("V", D, spaces.euclidean_space()))
    F = forms.variable("F", spaces.function_space("X", K, plane))
    p = forms.variable("p", plane)

    field = forms.compose(u, F)
    assert isinstance(field, nodes.Application)
    assert field.operator is u
    assert field.arguments == (F,)
    assert field.domain is K
    assert field.value_shape == u.value_shape
    assert field.argument_spaces == ()

    value = forms.apply(field, p)
    assert passes.expand_applications(value) is forms.apply(u, forms.apply(F, p))
    assert passes.expand_applications(forms.compose(u * u, F)) is field * field

    # An identity on another region still changes the domain of the result.
    assert passes.expand_applications(forms.compose(u, calculus.coordinate(D))) is u
    assert passes.expand_applications(forms.compose(u, calculus.coordinate(K))).domain is K
    assert passes.expand_applications(forms.compose(calculus.coordinate(D), F)) is F

    with pytest.raises(ValueError, match="coordinate field"):
        forms.compose(u, p)
    with pytest.raises(ValueError, match="invalid coordinate"):
        forms.compose(u, F[0])


def test_nested_spatial_composition():
    plane = spaces.euclidean_space(2)
    D = domains.domain("D", 2, plane)
    K = domains.domain("K", 2, plane)
    edge = domains.domain("edge", 1, spaces.euclidean_space(1))
    u = forms.variable("u", spaces.function_space("V", D, spaces.euclidean_space()))
    F = forms.variable("F", spaces.function_space("X", K, plane))
    G = forms.variable("G", spaces.function_space("Y", edge, plane))

    left = forms.compose(forms.compose(u, F), G)
    right = forms.compose(u, forms.compose(F, G))
    assert passes.expand_applications(left) is right
    assert right.domain is edge
    assert calculus.gradient(right).value_shape == (1,)

    # The full parent gradient and the derivative along the edge are distinct.
    parent = forms.compose(calculus.gradient(u), forms.compose(F, G))
    assert parent.value_shape == (2,)
    tangent = forms.compose(calculus.gradient(F), G) @ calculus.gradient(G)
    assert optimisation.lower_optimised(calculus.gradient(left)) is optimisation.lower_optimised(
        parent @ tangent
    )


def test_differentiate_spatial_composition():
    plane = spaces.euclidean_space(2)
    D = domains.domain("D", 2, plane)
    K = domains.domain("K", 2, plane)
    V = spaces.function_space("V", D, spaces.euclidean_space())
    X = spaces.function_space("X", K, plane)
    u, v = (forms.variable(name, V) for name in "uv")
    F, H = (forms.variable(name, X) for name in ("F", "H"))

    field = forms.compose(u, F)
    derivative = forms.compose(calculus.gradient(u), F)
    chain = derivative @ calculus.gradient(F)
    assert optimisation.lower_optimised(calculus.gradient(field)) is optimisation.lower_optimised(
        chain
    )

    variation = calculus.directional_derivative(field, (u, F), (v, H))
    expected = forms.compose(v, F) + derivative @ H
    assert passes.lower(variation) is passes.lower(expected)

    x = calculus.coordinate(D)

    # Bind both the outer function and the coordinate field before substitution.
    op = forms.operator(field, u, F)
    X = calculus.coordinate(K)
    curved = tensors.tensor((X[0] * X[0], X[1] + X[0]))
    result = forms.apply(op, x[0] * x[1], curved)
    polynomial = X[0] * X[0] * (X[1] + X[0])
    assert optimisation.lower_optimised(calculus.gradient(result)) is optimisation.lower_optimised(
        calculus.gradient(polynomial)
    )


def test_two_sided_penalty_with_reversed_orientation():
    plane = spaces.euclidean_space(2)
    K = domains.domain("K", 2, plane)
    E = domains.domain("E", 1, spaces.euclidean_space(1))
    V = spaces.function_space("V", K, spaces.euclidean_space())
    X = spaces.function_space("X", K, plane)
    u = forms.variable("u", (V, V))
    v = forms.variable("v", (V, V))
    F = forms.variable("F", (X, X))
    assert u[0] != u[1] and F[0] != F[1]

    t = calculus.coordinate(E)[0]
    plus = tensors.tensor((t, num(0)))
    minus = tensors.tensor((num(1) - t, num(0)))
    jump_u = forms.compose(u[0], plus) - forms.compose(u[1], minus)
    jump_v = forms.compose(v[0], plus) - forms.compose(v[1], minus)
    edge = forms.compose(F[0], plus)
    ds = geometry.density(edge)
    a = forms.operator(calculus.integral(jump_u * jump_v * ds, E), v, u)
    assert a.argument_spaces == ((V, V), (V, V))
    analysis.check_multilinear(a)
    assert {plus, minus} <= {
        n.point for n in algorithms.walk(a) if isinstance(n, nodes.Application)
    }
    assert passes.lower(a).argument_spaces == a.argument_spaces

    # The same physical x coordinate has opposite local parametrisations.
    x = calculus.coordinate(K)[0]
    jump = forms.operator(jump_u, u)
    continuous = forms.apply(jump, (x, num(1) - x))
    reversed_side = forms.apply(jump, (x, x))

    for i in (0, 1):
        point = tensors.tensor((num(i),))
        assert optimisation.lower_optimised(forms.apply(continuous, point)) in (
            nodes.Zero((), (), (), "real"),
            num(0.0),
        )
        assert optimisation.lower_optimised(forms.apply(reversed_side, point)) == num(2 * i - 1)

    n = tensors.tensor((num(0), num(-1)))
    normal = geometry.conormal(F[1], minus, n)
    assert normal.domain == E
    assert normal.value_shape == (2,)
    assert passes.lower(normal).value_shape == (2,)


def test_conormal_on_an_embedded_surface_uses_ambient_components():
    K = domains.domain("K", 2, spaces.euclidean_space(2))
    E = domains.domain("E", 1, spaces.euclidean_space(1))
    F = forms.variable("F", spaces.function_space("X", K, spaces.euclidean_space(3)))
    t = calculus.coordinate(E)[0]
    edge = tensors.tensor((t, num(0)))
    n = tensors.tensor((num(0), num(-1)))
    normal = geometry.conormal(F, edge, n)
    assert normal.domain == E
    assert passes.lower(normal).value_shape == (3,)

    with pytest.raises(ValueError, match="codimension-one"):
        geometry.conormal(F, calculus.coordinate(K), n)

    with pytest.raises(ValueError, match="wrong shape"):
        geometry.conormal(F, edge, tensors.tensor((num(0), num(1), num(0))))


def test_scalar_field_on_a_physical_domain_uses_inverse_coordinates():
    plane = spaces.euclidean_space(2)
    K = domains.domain("K", 2, plane)
    D = domains.domain("D", 2, plane)
    V = spaces.function_space("V", K, spaces.euclidean_space())
    u = forms.variable("u", V)
    x = calculus.coordinate(D)
    G = tensors.tensor((x[1], x[0]))
    physical = forms.compose(u, G)
    assert physical.domain == D
    assert physical.operator is u
    assert physical.point is G

    X = calculus.coordinate(K)
    F = tensors.tensor((X[1], X[0]))
    recovered = forms.compose(physical, F)
    assert optimisation.lower_optimised(recovered) is u

    expected = forms.compose(calculus.gradient(u), G) @ calculus.gradient(G)
    assert optimisation.lower_optimised(
        calculus.gradient(physical)
    ) is optimisation.lower_optimised(expected)


@pytest.mark.parametrize("ambient_dim", [2, 3])
@pytest.mark.parametrize("law", [geometry.covariant_piola, geometry.contravariant_piola])
def test_piola_image_from_explicit_coordinate_fields(ambient_dim, law):
    plane = spaces.euclidean_space(2)
    K = domains.domain("K", 2, plane)
    D = domains.domain("D", 2, spaces.euclidean_space(ambient_dim))
    F = forms.variable("F", spaces.function_space("X", K, D.ambient))
    G = forms.variable("G", spaces.function_space("Y", D, plane))
    V = spaces.function_space("V", K, plane)
    u, v = forms.variable("u", V), forms.variable("v", V)
    J = calculus.gradient(F)

    local = geometry.transform_components(u, law, J)
    assert local.domain == K
    if law == geometry.covariant_piola:
        expected = u @ tensors.inverse(J)
    else:
        expected = (u @ tensors.transpose(J)) / geometry.piola_scale(J)

    assert optimisation.lower_optimised(local) is optimisation.lower_optimised(expected)
    physical = forms.compose(local, G)
    E = forms.operator(physical, u)
    W = spaces.image(E)
    assert W.domain == D
    assert W.value_shape == (ambient_dim,)
    assert spaces.expansion(W) is E

    variation = calculus.directional_derivative(physical, u, v)
    assert passes.lower(variation) == passes.lower(forms.apply(E, v))
    assert passes.lower(calculus.divergence(physical)).value_shape == ()


def test_component_transform_checks_reference_axes():
    plane = spaces.euclidean_space(2)
    K = domains.domain("K", 2, plane)
    F = forms.variable("F", spaces.function_space("X", K, spaces.euclidean_space(3)))
    w = forms.variable("w", spaces.function_space("V", K, spaces.euclidean_space(3)))
    J = calculus.gradient(F)
    law = geometry.contravariant_piola
    with pytest.raises(ValueError, match="wrong extent"):
        geometry.transform_components(w, law, J)

    assert geometry.transform_components(w, law, J, inverse_map=True).value_shape == (2,)
