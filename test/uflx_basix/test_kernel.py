# SPDX-License-Identifier: MIT
"""Physical sources of cell kernel inputs and outputs."""

import basix
import numpy as np
import pytest

from uflx import nodes
from uflx.binding import value_substitution
from uflx.calculus import gradient, integral
from uflx.forms import form, function, tensor_product, value_space
from uflx.geometry import coordinate_chart, domain, facet, traces
from uflx.optimisation import extract_blocks
from uflx_basix.bindings import Bindings
from uflx_basix.cells import cell
from uflx_basix.discretisation import discretise, dofs, tabulate_form
from uflx_basix.reconstruction import Side, pull_back, reference_field
from uflx_basix.spaces import function_space
from uflx_basix.tabulation import BasisTable
from uflx_extensions.literals import literal_values
from uflx_extensions.quadrature import apply_quadrature


@pytest.fixture
def triangle():
    K = cell(basix.CellType.triangle)
    P, Q = (basix.create_element(basix.ElementFamily.P, K.cell_type, i) for i in (1, 2))
    X = tensor_product(function_space(K, P), value_space((2,)))
    return function(X, "x"), P, Q, basix.make_quadrature(K.cell_type, 4)


def test_poisson(triangle):
    x, P, Q, rule = triangle
    D = domain("D", 2, 2)
    V = function_space(D, Q)
    v, u = (function(V, name) for name in "vu")
    a = form(integral(gradient(v) @ gradient(u), D), v, u)
    sources = Bindings()
    reference = pull_back(a, x, bindings=sources)
    local = discretise(reference, bindings=sources)
    grouped, tables = tabulate_form(apply_quadrature(local, rule), bindings=sources)

    inputs = (dofs(x),)
    kernel = form(value_substitution(tables)(grouped), *inputs)
    bindings = sources.for_kernel(kernel, *inputs)
    assert kernel.free_functions == ()
    (coords,) = bindings.inputs
    assert coords.source is x and coords.array == dofs(x)
    assert bindings.outputs == (a.bound(),)
    assert str(x.space) == ("TensorProductSpace\n├── BasixSpace(triangle P1)\n└── ValueSpace(2)")
    assert str(kernel).splitlines()[:2] == ["Form(v0)", "└── Form(v1, v2)"]
    assert (
        str(bindings)
        == """Form(v0)
  v0  x
    TensorProductSpace
    ├── BasixSpace(triangle P1)
    └── ValueSpace(2)
Form(v1, v2)
  v1
    MappedSpace(D)
    └── BasixSpace(triangle P2)
  v2
    MappedSpace(D)
    └── BasixSpace(triangle P2)"""
    )

    inputs = (dofs(x), *tables)
    runtime = form(grouped, *inputs)
    data = sources.for_kernel(runtime, *inputs)
    assert data.outputs == bindings.outputs
    assert str(runtime).splitlines()[1] == "└── Form(v4, v5)"
    assert f"  v3  {data.inputs[3].array}\n    BasisTable(" in str(data)
    assert "Form(v4, v5)\n  v4\n" in str(data)
    geometry, weights, *basis = data.inputs
    assert geometry == coords
    assert weights.source is tables.sources[weights.array]
    np.testing.assert_array_equal(weights.value.values, rule[1])
    assert [b.value for b in data.inputs[1:]] == list(tables.values())
    assert all(isinstance(b.source, BasisTable) for b in basis)
    assert {b.source.element for b in basis} == {P, Q}
    for b in basis:
        assert b.source.order == 1
        np.testing.assert_allclose(
            b.value.values, b.source.element.tabulate(1, rule[0]), atol=1e-14
        )

    # Keep just the weights open and place them before the coordinates.
    weights, *bases = tables
    fixed = value_substitution({b: tables[b] for b in bases})(grouped)
    inputs = (weights, dofs(x))
    partial = form(fixed, *inputs)
    selected = sources.for_kernel(partial, *inputs)
    assert not partial.free_functions
    assert selected.inputs == (data.inputs[1], coords)
    assert "Form(v2, v3)" in str(selected)


def test_mixed_coefficients(triangle):
    x, P, Q, rule = triangle
    D = domain("D", 2, 2)
    V, W = function_space(D, Q), function_space(D, P)
    v, u, k = (function(V, name) for name in "vuk")
    q, p = (function(W, name) for name in "qp")
    scale = function(value_space(), "scale")
    a = form(integral(scale * k * (v * u + q * p), D), (v, q), (u, p))
    sources = Bindings()
    reference = pull_back(a, x, bindings=sources)
    local = discretise(reference, bindings=sources)
    grouped, tables = tabulate_form(apply_quadrature(local, rule), bindings=sources)
    inputs = (dofs(reference_field(k, x.domain)), scale, dofs(x))
    assert [sources.inputs[array].source for array in inputs] == [k, scale, x]
    kernel = form(value_substitution(tables)(grouped), *inputs)
    bindings = sources.for_kernel(kernel, *inputs)
    assert [line for line in str(bindings).splitlines() if line.startswith("  v")][:3] == [
        "  v0  k",
        "  v1  scale",
        "  v2  x",
    ]
    assert [i.source for i in bindings.inputs] == [k, scale, x]
    assert kernel.free_functions == ()
    (v, q), (u, p) = a.opened.arguments
    assert bindings.outputs == ((v, u), (v, p), (q, u), (q, p))
    assert "Form((v3, v4), (v5, v6))" in str(bindings)
    blocks = extract_blocks(kernel.opened.body)
    assert [b.value_shape for b in blocks.values()] == [(6, 6), (6, 3), (3, 6), (3, 3)]
    assert [isinstance(b, nodes.Zero) for b in blocks.values()] == [False, True, True, False]


@pytest.mark.parametrize("direct", [False, True])
def test_custom_array(triangle, direct):
    x, P, _, rule = triangle
    D = domain("D", 2, 2)
    V = function_space(D, P)
    v, k = (function(V, name) for name in "vk")
    a = form(integral(k * v, D), v)
    sources = Bindings()
    reference = pull_back(a, x, bindings=sources)
    (field,) = sources.fields
    assert sources.fields[field] is k

    data = function(value_space((P.dim,)), "data")
    coefficients = {field: data}
    if direct:
        sampled = apply_quadrature(reference, rule)
        grouped, tables = tabulate_form(sampled, coefficients=coefficients, bindings=sources)
        assert grouped == tabulate_form(sampled, coefficients=coefficients)[0]
    else:
        local = discretise(reference, coefficients=coefficients, bindings=sources)
        grouped, tables = tabulate_form(apply_quadrature(local, rule), bindings=sources)

    inputs = (data, dofs(x))
    kernel = form(value_substitution(tables)(grouped), *inputs)
    bindings = sources.for_kernel(kernel, *inputs)
    assert not kernel.free_functions
    assert [i.source for i in bindings.inputs] == [k, x]
    assert bindings.outputs == (a.bound(),)


def test_facet_sources(triangle):
    x, P, _, _ = triangle
    y = function(x.space, "y")
    D = domain("D", 2, 2)
    F = facet("F", D, D)
    V = function_space(D, P)
    v, k = (function(V, name) for name in "vk")
    left, right = traces(k * v, F)
    a = form(integral(left - right, F), v)

    sources = Bindings()
    reference = pull_back(a, (Side(x, 0, 0), Side(y, 1, 0)), bindings=sources)
    discretise(reference, bindings=sources)
    (argument,) = a.bound()
    assert sources.slots == ((argument, argument),)
    for side in (0, 1):
        field = reference_field(k, x.domain, side=side)
        assert sources.inputs[dofs(field)].source is k


def test_chart_functional(triangle):
    x, P, _, rule = triangle
    chart = coordinate_chart(x)
    k = function(function_space(chart, P), "k")
    a = form(integral(k * k, chart))
    sources = Bindings()
    local = discretise(a, bindings=sources)
    grouped, tables = tabulate_form(apply_quadrature(local, rule), bindings=sources)
    inputs = (dofs(x), dofs(k))
    kernel = form(value_substitution(tables)(grouped.opened.body), *inputs)
    bindings = sources.for_kernel(kernel, *inputs)
    assert [i.source for i in bindings.inputs] == [x, k]
    assert bindings.outputs == ((),)
    assert not kernel.opened.body.argument_spaces
    assert not kernel.free_functions
    with pytest.raises(ValueError, match="inputs"):
        sources.for_kernel(kernel, *reversed(inputs))


def test_binding_is_external(triangle):
    x, P, _, rule = triangle
    D = domain("D", 2, 2)
    V = function_space(D, P)
    v = function(V, "v")

    def lower(name):
        f = function(V, name)
        a = form(integral(f * v, D), v)
        sources = Bindings()
        reference = pull_back(a, x, bindings=sources)
        local = discretise(reference, bindings=sources)
        grouped, tables = tabulate_form(apply_quadrature(local, rule), bindings=sources)
        inputs = (dofs(x), dofs(reference_field(f, x.domain)))
        kernel = form(value_substitution(tables)(grouped), *inputs)
        return kernel, sources.for_kernel(kernel, *inputs)

    left, first = lower("left")
    right, second = lower("right")
    assert left == right
    assert first.inputs[1].source != second.inputs[1].source


@pytest.mark.parametrize("product_rule", [False, True])
def test_factor_points(product_rule):
    """Each interval table records exactly the coordinates used for that factor."""
    K = cell(basix.CellType.quadrilateral)
    D = domain("D", 2, 2)
    args = basix.ElementFamily.P, K.cell_type, 1, basix.LagrangeVariant.equispaced
    P = basix.create_element(*args, dof_ordering=basix.finite_element.tp_dof_ordering(*args))
    x = function(tensor_product(function_space(K, P), value_space((2,))), "x")
    v = function(function_space(D, P), "v")
    a = form(integral(v, D), v)
    if product_rule:
        rule = basix.make_quadrature(basix.CellType.interval, 2)
        quadrature = (rule, rule)
    else:
        quadrature = basix.make_quadrature(K.cell_type, 2)

    sources = Bindings()
    reference = pull_back(a, x, bindings=sources)
    local = discretise(reference, factorise=True, bindings=sources)
    grouped, tables = tabulate_form(apply_quadrature(local, quadrature), bindings=sources)
    inputs = (dofs(x, factorise=True), *tables)
    kernel = form(grouped, *inputs)
    bindings = sources.for_kernel(kernel, *inputs)
    assert bindings.inputs[0].source is x
    assert bindings.inputs[0].array.value_shape == (2, 2, 2)
    bases = [t for t in tables if isinstance(tables.sources[t], BasisTable)]
    assert len(bases) == (1 if product_rule else 2)
    for table in bases:
        source = tables.sources[table]
        points = np.asarray(literal_values(source.point_source))
        assert points.shape[1] == 1
        expected = source.element.tabulate(source.order, points)
        np.testing.assert_allclose(tables[table].values, expected, atol=1e-14)
