"""Application of fields at points and along coordinate expressions."""

import pytest

from uflx import (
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
from uflx.arithmetic import num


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
    assert sample is calculus.evaluate_at(u, b)
    composed = forms.apply(forms.compose(u, F), b)
    position = passes.expand_applications(forms.apply(F, b))
    assert passes.expand_applications(composed) is calculus.evaluate_at(u, position)

    constant = binding.replace(sample, {u: num(1)})
    assert passes.expand_applications(constant) is num(1)
    assert forms.apply(u, calculus.coordinate(plane)).domain == plane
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
    assert isinstance(optimisation.lower_optimised(calculus.gradient(sample, D)), nodes.Zero)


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


def test_cell_selection_is_linear_and_facet_coordinates_are_fields():
    class Cell(nodes.AbstractReferenceCell):
        identifier = "test.FieldApplicationCell"
        _dimension: int

        @property
        def dimension(self):
            return self._dimension

        @property
        def num_vertices(self):
            return self.dimension + 1

    K, edge = Cell(2), Cell(1)
    plane = spaces.euclidean_space(2)
    F = forms.variable("F", spaces.function_space("X", K, plane))
    cells = geometry.parametrisation(F)
    cell = cells[0]
    V = spaces.function_space("V", cells.target, spaces.euclidean_space())
    u, v = forms.variable("u", V), forms.variable("v", V)
    local = geometry.pull_back(u, cell)
    optimisation.check_multilinear(forms.operator(local, u))
    variation = calculus.directional_derivative(local, u, v)
    assert passes.apply_derivatives(variation) is geometry.pull_back(v, cell)

    t = calculus.coordinate(edge)[0]
    inclusion = tensors.tensor((t, num(1) - t))
    assert geometry.induced_coordinates(cell, inclusion) is forms.compose(F, inclusion)
    assert geometry.restrict(u, cell, inclusion).expression is forms.compose(local, inclusion)
