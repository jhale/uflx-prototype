# SPDX-License-Identifier: MIT
"""Geometry supplied after field spaces and argument bindings have been fixed."""

import basix
import pytest

from uflx import binding, calculus, domains, forms, geometry, optimisation, passes, spaces
from uflx.arithmetic import num
from uflx.geometry import parametrisation
from uflx_basix import cells
from uflx_basix import spaces as basix_spaces


def test_one_poisson_form_on_two_geometries():
    K = cells.cell(basix.CellType.triangle)
    plane = spaces.euclidean_space(2)
    D = domains.domain("Ω", 2, plane)
    element = basix.create_element(basix.ElementFamily.P, K.cell_type, 2)
    V = basix_spaces.function_space(D, element)
    u, v = (forms.variable(name, V) for name in ("u", "v"))
    a = forms.operator(calculus.integral(calculus.gradient(u) @ calculus.gradient(v), D), v, u)
    P = spaces.expansion(V)
    transported = forms.compose(a, P, P)

    X = spaces.function_space("X", K, plane)
    x, y = (forms.variable(name, X) for name in ("x", "y"))
    first = geometry.change_variables(transported, x)
    second = geometry.change_variables(transported, y)
    assert first.argument_spaces == second.argument_spaces == transported.argument_spaces
    assert first != second
    assert binding.replace(first, {x: y}) is second
    assert not binding.occurs(x, transported)
    assert not hasattr(D, "coordinates")

    mesh = parametrisation(x, D)
    body, arguments = transported.opened
    expected = forms.operator(calculus.reference_integral(body.expression, mesh[0]), *arguments)
    assert optimisation.lower_optimised(first) == optimisation.lower_optimised(expected)
    variation = calculus.directional_derivative(first, x, y)
    reference = calculus.directional_derivative(expected, x, y)
    assert passes.lower(variation) == passes.lower(reference)


def test_nested_integrals_on_a_disjoint_union():
    K = cells.cell(basix.CellType.interval)
    T = domains.disjoint_union(K, K)
    line = spaces.euclidean_space(1)
    D = domains.domain("D", 1, line)
    x = forms.variable("x", spaces.function_space("X", T, line))
    length = calculus.integral(num(1), D)
    average = calculus.integral(calculus.coordinate(D)[0] / length, D)

    def measure(i):
        return geometry.density(geometry.pull_back(x, T[i]))

    total = calculus.integral(measure(0), K) + calculus.integral(measure(1), K)
    expected = sum(
        (
            calculus.integral(geometry.pull_back(x, T[i])[0] / total * measure(i), K)
            for i in range(2)
        ),
        num(0),
    )
    assert optimisation.lower_optimised(
        geometry.change_variables(average, x)
    ) == optimisation.lower_optimised(expected)


def test_cell_selection_requires_matching_dimensions_and_unique_coordinates():
    K = cells.cell(basix.CellType.triangle)
    D = domains.domain("D", 2, spaces.euclidean_space(2))
    x = calculus.coordinate(K)
    cell = geometry.cell_map(D, 0, x)
    assert geometry.cell_coordinates(cell) is x
    assert cell.target is D

    with pytest.raises(TypeError, match="requires coordinates"):
        geometry.cell_map(D, 0)

    with pytest.raises(ValueError, match="dimensions"):
        geometry.cell_map(domains.facet("F", D), 0, x)


def test_distinct_regions_can_share_a_coordinate_field():
    K = cells.cell(basix.CellType.triangle)
    plane = spaces.euclidean_space(2)
    fluid = domains.domain("fluid", 2, plane)
    solid = domains.domain("solid", 2, plane)
    x = calculus.coordinate(K)
    first = parametrisation(x, fluid)
    second = parametrisation(x, solid)
    assert first[0] != second[0]
    assert geometry.cell_coordinates(first[0]) is geometry.cell_coordinates(second[0]) is x
    u = forms.variable("u", spaces.function_space("V", fluid, plane))
    with pytest.raises(ValueError):
        geometry.pull_back(u, second[0])
