# SPDX-License-Identifier: MIT
"""Physical sources of cell kernel inputs and outputs."""

from functools import Placeholder

import basix
import numpy as np
import pytest

from uflx import algorithms, forms, geometry, nodes, optimisation, passes, spaces
from uflx._src.extension import map_argument
from uflx.arithmetic import num
from uflx.binding import replace, value_substitution
from uflx.calculus import gradient, integral
from uflx.domains import disjoint_union, domain, facet, parametrised_domain
from uflx.forms import operator, variable
from uflx.geometry import traces
from uflx.optimisation import extract_blocks
from uflx.spaces import euclidean_space, tensor_product_space
from uflx_basix import facets, sampling
from uflx_basix import spaces as basix_spaces
from uflx_basix.bindings import KernelInput, bind_kernel
from uflx_basix.cells import cell
from uflx_basix.discretisation import discretise, dofs
from uflx_basix.spaces import function_space
from uflx_basix.tabulation import BasisTable
from uflx_extensions.literals import literal_values
from uflx_extensions.quadrature import apply_quadrature, discrete_integral


@pytest.fixture
def triangle():
    K = cell(basix.CellType.triangle)
    P, Q = (basix.create_element(basix.ElementFamily.P, K.cell_type, i) for i in (1, 2))
    X = tensor_product_space(function_space(K, P), euclidean_space(2))
    W = spaces.function_space("W", K, spaces.euclidean_space())
    rule = basix.make_quadrature(K.cell_type, 4)
    return variable("x", X), P, Q, discrete_integral(spaces.dual_space(W), rule)


def _transport(a):
    return forms.compose(a, *map_argument(spaces.expansion, a.argument_spaces))


def _local(a, *coefficients):
    """Keep free physical sources attached to their arrays across composition."""
    lifted = _transport(operator(a, *coefficients))
    local = discretise(_reference(lifted))

    return passes.expand_applications(
        forms.apply(local, *([Placeholder] * a.arity), *map(dofs, coefficients))
    )


def _reference(a):
    return passes.expand_pull_backs(passes.expand_integrals(a))


def test_discretise_requires_reference_forms(triangle):
    x, P, _, _ = triangle
    M = parametrised_domain(x)
    V = function_space(M, P)
    u = variable("u", V)
    a = operator(integral(u, M), u)

    D = domain("D", 2, spaces.euclidean_space(2))
    w = variable("w", function_space(D, P))
    named = operator(integral(w, D), w)

    # Changing the integration domain alone leaves a physical field under a pull-back.
    for physical in (named, a, passes.expand_integrals(a), operator(u, u)):
        with pytest.raises(ValueError, match="Expected a reference form"):
            discretise(physical)

    with pytest.raises(ValueError, match="Expected a reference form"):
        discretise(passes.lower(a))
    transported = _transport(a)
    assert discretise(passes.lower(transported)) == discretise(_reference(transported))

    # A nested integral of a constant still needs the physical measure.
    volume = integral(num(1), M)
    nested = operator(integral(volume, x.domain))
    with pytest.raises(ValueError, match="Expected a reference form"):
        discretise(nested)

    local = discretise(_reference(nested))
    assert tuple(f for f in local.free_variables if f.domain is None) == (dofs(x),)


@pytest.mark.parametrize("operation", [integral, gradient])
def test_discretise_preserves_addition(triangle, operation):
    """Expand both occurrences of u and leave collecting them to the optimiser."""
    x, P, _, _ = triangle
    K = x.domain
    u = variable("u", function_space(K, P))
    local = discretise(operator(operation(u + u, K), u))

    sums = [node for node in algorithms.walk(local) if isinstance(node, nodes.Sum)]
    assert sums
    assert all(s.first == s.second and isinstance(s.first, nodes.IndexSum) for s in sums)

    optimised = optimisation.optimise(local)
    doubled = discretise(operator(operation(num(2.0) * u, K), u))
    assert optimised != local
    assert optimised == optimisation.optimise(doubled)


def test_poisson(triangle):
    x, P, Q, rule = triangle
    D = domain("D", 2, spaces.euclidean_space(2))
    V = function_space(D, Q)
    v, u = (variable(name, V) for name in "vu")
    a = operator(integral(gradient(v) @ gradient(u), D), v, u)
    substitutions = {D: parametrised_domain(x, D)}
    a_h = replace(a, substitutions)
    local = discretise(_reference(_transport(a_h)))
    grouped, tables = sampling.sample(apply_quadrature(local, rule))

    inputs = (dofs(x),)
    fixed = value_substitution(tables)(grouped)
    bindings = bind_kernel(a, fixed)
    kernel = bindings.kernel
    assert kernel is operator(fixed, *inputs)
    assert kernel.free_variables == ()
    (coords,) = bindings.inputs
    assert coords.source is x and coords.array == dofs(x)
    assert bindings.outputs == (a.bound(),)
    assert str(x.space) == ("TensorProductSpace\n├── Image(triangle P1)\n└── EuclideanSpace(2)")
    assert str(kernel).splitlines()[:2] == ["Operator(v0)", "└── Operator(v1, v2)"]
    assert (
        str(bindings)
        == """Operator(v0)
  v0  x
    TensorProductSpace
    ├── Image(triangle P1)
    └── EuclideanSpace(2)
Operator(v1, v2)
  v1
    Image(on D)
    └── Image(triangle P2)
  v2
    Image(on D)
    └── Image(triangle P2)"""
    )

    data = bind_kernel(a, grouped, dofs(x), *tables.inputs)
    runtime = data.kernel
    assert data.outputs == bindings.outputs
    assert str(runtime).splitlines()[1] == "└── Operator(v4, v5)"
    assert f"  v3  {data.inputs[3].array}\n    BasisTable(" in str(data)
    assert "Operator(v4, v5)\n  v4\n" in str(data)
    geometry, weights, *basis = data.inputs
    assert geometry == coords
    assert weights.source is tables.sources[weights.array]
    points, w = basix.make_quadrature(x.domain.cell_type, 4)
    np.testing.assert_array_equal(weights.value.values, w)
    assert [b.value for b in data.inputs[1:]] == list(tables.values())
    assert all(isinstance(b.source, BasisTable) for b in basis)
    assert {b.source.element for b in basis} == {P, Q}
    for b in basis:
        assert b.source.order == 1
        np.testing.assert_allclose(b.value.values, b.source.element.tabulate(1, points), atol=1e-14)

    # Keep just the weights open and place them before the coordinates.
    weights, *bases = tables
    fixed = value_substitution({b: tables[b] for b in bases})(grouped)
    selected = bind_kernel(a, fixed, tables.input(weights))
    partial = selected.kernel
    assert not partial.free_variables
    assert selected.inputs == (data.inputs[1], coords)
    assert "Operator(v2, v3)" in str(selected)


def test_mixed_coefficients(triangle):
    x, P, Q, rule = triangle
    D = domain("D", 2, spaces.euclidean_space(2))
    V, W = function_space(D, Q), function_space(D, P)
    v, u, k = (variable(name, V) for name in "vuk")
    q, p = (variable(name, W) for name in "qp")
    scale = variable("scale", euclidean_space())
    a = operator(integral(scale * k * (v * u + q * p), D), (v, q), (u, p))
    substitutions = {D: parametrised_domain(x, D)}
    a_h = replace(a, substitutions)
    local = _local(a_h, replace(k, substitutions))
    grouped, tables = sampling.sample(apply_quadrature(local, rule))
    fixed = value_substitution(tables)(grouped)
    coeff = dofs(replace(k, substitutions))
    automatic = bind_kernel(a, fixed)
    assert automatic.kernel is operator(fixed, scale, coeff, dofs(x))
    assert [i.source for i in automatic.inputs] == [scale, k, x]
    assert not automatic.kernel.free_variables

    geometry_first = bind_kernel(a, fixed, dofs(x))
    assert geometry_first.kernel is operator(fixed, dofs(x), scale, coeff)
    assert [i.source for i in geometry_first.inputs] == [x, scale, k]

    runtime = bind_kernel(a, grouped, *tables.inputs)
    assert runtime.inputs == tables.inputs + automatic.inputs
    assert runtime.kernel is operator(grouped, *tables, scale, coeff, dofs(x))
    assert not runtime.kernel.free_variables

    inputs = (coeff, scale, dofs(x))
    bindings = bind_kernel(a, fixed, *inputs)
    kernel = bindings.kernel
    assert kernel is operator(fixed, *inputs)
    assert [line for line in str(bindings).splitlines() if line.startswith("  v")][:3] == [
        "  v0  k",
        "  v1  scale",
        "  v2  x",
    ]
    assert [i.source for i in bindings.inputs] == [k, scale, x]
    assert kernel.free_variables == ()
    (v, q), (u, p) = a.opened.arguments
    assert bindings.outputs == ((v, u), (v, p), (q, u), (q, p))
    assert "Operator((v3, v4), (v5, v6))" in str(bindings)
    blocks = extract_blocks(kernel.opened.body)
    assert [b.value_shape for b in blocks.values()] == [(6, 6), (6, 3), (3, 6), (3, 3)]
    assert [isinstance(b, nodes.Zero) for b in blocks.values()] == [False, True, True, False]


@pytest.mark.parametrize("named", [False, True])
def test_coefficient_identity_on_parametrisation(triangle, named):
    x, P, Q, rule = triangle
    D = domain("D", 2, spaces.euclidean_space(2))
    V = function_space(D, P)
    if named:
        field = spaces.function_space("conductivity", D, spaces.euclidean_space())
        body, (w,) = spaces.expansion(V).opened
        V = spaces.image(operator(body, w, target=field))

    k = variable("k", V)
    h = variable("k", function_space(D, Q))
    a = operator(integral(k * h, D))
    substitutions = {D: parametrised_domain(x, D)}
    a_h = replace(a, substitutions)
    local = _local(a_h, replace(k, substitutions), replace(h, substitutions))
    grouped, tables = sampling.sample(apply_quadrature(local, rule))
    fixed = value_substitution(tables)(grouped)
    k_h, h_h = replace(k, substitutions), replace(h, substitutions)
    inputs = (dofs(k_h), dofs(h_h))

    physical = bind_kernel(a, fixed, *inputs)
    assert [arg.source for arg in physical.inputs] == [k, h, x]
    assert set(bind_kernel(a, fixed).inputs) == set(physical.inputs)
    assert [arg.source for arg in bind_kernel(a_h, fixed, *inputs).inputs] == [k_h, h_h, x]

    override = KernelInput(dofs(k_h), k_h)
    assert bind_kernel(a, fixed, override).inputs[0] is override


@pytest.mark.parametrize("direct", [False, True])
def test_custom_array(triangle, direct):
    x, P, _, rule = triangle
    D = domain("D", 2, spaces.euclidean_space(2))
    V = function_space(D, P)
    v, k = (variable(name, V) for name in "vk")
    a = operator(integral(k * v, D), v)
    substitutions = {D: parametrised_domain(x, D)}
    a_h = replace(a, substitutions)
    field = replace(k, substitutions)

    data = variable("data", euclidean_space(P.dim))
    P = spaces.expansion(field.space)
    k_hat = variable("k", P.argument_spaces[0])
    coefficients = {k_hat: data}
    lifted = value_substitution({field: forms.apply(P, k_hat)})(_transport(a_h))
    a_ref = _reference(lifted)
    if direct:
        sampled = apply_quadrature(a_ref, rule)
        grouped, tables = sampling.sample(sampled, coefficients=coefficients)
    else:
        local = discretise(a_ref, coefficients=coefficients)
        grouped, tables = sampling.sample(apply_quadrature(local, rule))

    inputs = (data, dofs(x))
    fixed = value_substitution(tables)(grouped)
    bindings = bind_kernel(a, fixed, KernelInput(data, k))
    kernel = bindings.kernel
    assert kernel is operator(fixed, *inputs)
    assert not kernel.free_variables
    assert [i.source for i in bindings.inputs] == [k, x]
    assert bindings.outputs == (a.bound(),)
    with pytest.raises(ValueError, match="binders must be distinct"):
        bind_kernel(a, fixed, KernelInput(data, k), data)


@pytest.mark.parametrize("lower", [_reference, passes.lower])
def test_facet_sources(triangle, lower):
    x, P, _, _ = triangle
    T = disjoint_union(x.domain, x.domain)
    D = domain("D", 2, spaces.euclidean_space(2))
    F = facet("F", D, D)
    V = function_space(D, P)
    v, k = (variable(name, V) for name in "vk")
    left, right = traces(k * v, F)
    a = operator(integral(left - right, F), v)

    X = tensor_product_space(function_space(T, P, P), euclidean_space(2))
    coordinates = variable("x", X)
    x, y = basix_spaces.cell_fields(coordinates)
    M = parametrised_domain(coordinates, D)
    sides = tuple(facets.subentity(M[i], dimension=1, local_entity=i) for i in range(2))
    substitutions = facets.trace_substitutions(F, sides)
    substitutions[V] = function_space(M, P, P)
    a_h = replace(a, substitutions)
    edge = cell(basix.CellType.interval)
    W = spaces.function_space("W", edge, spaces.euclidean_space())
    rule = discrete_integral(spaces.dual_space(W), basix.make_quadrature(edge.cell_type, 4))
    field = replace(k, substitutions)
    P = spaces.expansion(field.space)
    k_hat = variable("k", P.argument_spaces[0])
    lifted = value_substitution({field: forms.apply(P, k_hat)})(_transport(a_h))
    arrays = tuple(map(dofs, basix_spaces.cell_fields(field)))
    data = dict(zip(basix_spaces.cell_fields(k_hat), arrays, strict=True))
    local = discretise(lower(lifted), coefficients=data)
    sampled = apply_quadrature(local, rule)
    grouped, tables = sampling.sample(sampled)
    fixed = value_substitution(tables)(grouped)
    bindings = bind_kernel(a, fixed, *arrays, dofs(x), dofs(y))
    (argument,) = a.bound()
    assert bindings.slots == ((argument, argument),)
    assert [i.source for i in bindings.inputs] == [k, k, x, y]
    assert [i.side for i in bindings.inputs] == [0, 1, None, None]

    automatic = bind_kernel(a, fixed)
    assert {i.array: i.side for i in automatic.inputs if i.source is k} == {
        arrays[0]: 0,
        arrays[1]: 1,
    }


@pytest.mark.parametrize("lower", [_reference, passes.lower])
def test_mixed_trace_operators(triangle, lower):
    """Two incidence maps of the same domain give independent mixed slots."""
    x, P, Q, _ = triangle
    T = disjoint_union(x.domain, x.domain)
    D = domain("D", 2, spaces.euclidean_space(2))
    F = facet("F", D, D)
    V = spaces.function_space("V", D, spaces.euclidean_space())
    W = spaces.function_space("W", D, spaces.euclidean_space())
    u, v = variable("u", V), variable("v", W)
    plus, minus = traces(u + v, F)
    a = operator(integral(plus - minus, F), (u, v))

    X = tensor_product_space(function_space(T, P, P), euclidean_space(2))
    M = parametrised_domain(variable("x", X), D)
    sides = tuple(facets.subentity(M[i], dimension=1, local_entity=0) for i in range(2))
    substitutions = facets.trace_substitutions(F, sides)
    substitutions[V] = function_space(M, P, Q)
    substitutions[W] = function_space(M, Q, P)
    a_h = replace(a, substitutions)
    assert len(a_h.bound()) == 2

    for operation in geometry.trace_operators(F):
        assert isinstance(substitutions[operation], nodes.Operator)

    transported = _transport(a_h)
    a_ref = lower(transported)
    assert a_ref.opened.body.integration_domain is substitutions[F].source
    assert a_ref.argument_spaces == transported.argument_spaces

    local = discretise(a_ref)
    ((left, right),) = local.opened.arguments
    assert [f.value_shape for f in left] == [(P.dim,), (Q.dim,)]
    assert [f.value_shape for f in right] == [(Q.dim,), (P.dim,)]
    # Only the integration measure needs geometry in this value-only form.
    assert tuple(f for f in local.free_variables if f.domain is None) == (
        dofs(basix_spaces.cell_fields(M.coordinates)[0]),
    )
    assert len(bind_kernel(a_h, local).outputs) == 4

    with pytest.raises(ValueError, match="trace order"):
        facets.trace_substitutions(F, sides[::-1])

    with pytest.raises(ValueError, match="trace order"):
        facets.trace_substitutions(F, (sides[0], sides[0]))

    with pytest.raises(ValueError, match="per facet side"):
        facets.trace_substitutions(F, sides[:1])

    with pytest.raises(ValueError, match="another parent"):
        facets.trace_substitutions(
            facet("G", domain("other", 2, spaces.euclidean_space(2))), sides[:1]
        )


def test_trace_sources_on_distinct_domains(triangle):
    x, P, _, _ = triangle
    y = variable("y", x.space)
    A, B = domain("A", 2, spaces.euclidean_space(2)), domain("B", 2, spaces.euclidean_space(2))
    F = facet("F", A, B)
    u = variable("u", function_space(A, P))
    v = variable("v", function_space(B, P))
    left, right = traces((gradient(u), gradient(v)), F)
    a = operator(integral(left @ right, F))

    sides = (
        facets.subentity(parametrised_domain(x, A), dimension=1, local_entity=0),
        facets.subentity(parametrised_domain(y, B), dimension=1, local_entity=1, permutation=1),
    )
    substitutions = facets.trace_substitutions(F, sides)
    a_h = replace(a, substitutions)
    local = _local(a_h, replace(u, substitutions), replace(v, substitutions))
    edge = cell(basix.CellType.interval)
    W = spaces.function_space("W", edge, spaces.euclidean_space())
    rule = discrete_integral(spaces.dual_space(W), basix.make_quadrature(edge.cell_type, 4))
    grouped, tables = sampling.sample(apply_quadrature(local, rule))
    inputs = bind_kernel(a, value_substitution(tables)(grouped)).inputs
    assert {i.source: i.side for i in inputs} == {u: 0, v: 1, x: None, y: None}


def test_parametrisation_functional(triangle):
    x, P, _, rule = triangle
    mesh = parametrised_domain(x)
    k = variable("k", function_space(mesh, P))
    a = operator(integral(k * k, mesh))
    local = _local(a, k)
    grouped, tables = sampling.sample(apply_quadrature(local, rule))
    inputs = (dofs(x), dofs(k))
    body = value_substitution(tables)(grouped.opened.body)
    bindings = bind_kernel(a, body, *inputs)
    kernel = bindings.kernel
    assert [i.source for i in bindings.inputs] == [x, k]
    assert bindings.outputs == ((),)
    assert not kernel.opened.body.argument_spaces
    assert not kernel.free_variables
    reversed_call = bind_kernel(a, body, *reversed(inputs))
    assert [i.source for i in reversed_call.inputs] == [k, x]
    assert bind_kernel(a, body, dofs(x)) == bindings
    assert bind_kernel(a, body, dofs(k)) == reversed_call


def test_binding_is_external(triangle):
    x, P, _, rule = triangle
    D = domain("D", 2, spaces.euclidean_space(2))
    V = function_space(D, P)
    v = variable("v", V)

    def lower(name):
        f = variable(name, V)
        a = operator(integral(f * v, D), v)
        substitutions = {D: parametrised_domain(x, D)}
        a_h = replace(a, substitutions)
        local = _local(a_h, replace(f, substitutions))
        grouped, tables = sampling.sample(apply_quadrature(local, rule))
        inputs = (dofs(x), dofs(replace(f, substitutions)))
        info = bind_kernel(a, value_substitution(tables)(grouped), *inputs)
        return info.kernel, info

    left, first = lower("left")
    right, second = lower("right")
    assert left == right
    assert first.inputs[1].source != second.inputs[1].source


@pytest.mark.parametrize("product_rule", [False, True])
def test_factor_points(product_rule):
    """Each interval table records exactly the coordinates used for that factor."""
    K = cell(basix.CellType.quadrilateral)
    D = domain("D", 2, spaces.euclidean_space(2))
    args = basix.ElementFamily.P, K.cell_type, 1, basix.LagrangeVariant.equispaced
    P = basix.create_element(*args, dof_ordering=basix.finite_element.tp_dof_ordering(*args))
    x = variable("x", tensor_product_space(function_space(K, P), euclidean_space(2)))
    v = variable("v", function_space(D, P))
    a = operator(integral(v, D), v)
    W = spaces.function_space("W", K, spaces.euclidean_space())
    if product_rule:
        rule = basix.make_quadrature(basix.CellType.interval, 2)
        quadrature = discrete_integral(spaces.dual_space(W), rule, rule)
    else:
        quadrature = discrete_integral(spaces.dual_space(W), basix.make_quadrature(K.cell_type, 2))

    a_h = replace(a, {D: parametrised_domain(x, D)})
    local = discretise(_reference(_transport(a_h)), factorise=True)
    assert optimisation.optimise(
        discretise(passes.lower(_transport(a_h)), factorise=True)
    ) == optimisation.optimise(local)
    grouped, tables = sampling.sample(apply_quadrature(local, quadrature))
    bindings = bind_kernel(a, grouped, dofs(x, factorise=True), *tables.inputs)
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


def test_mixed_output_order(triangle):
    x, P, Q, rule = triangle
    D = domain("mixed", 2, spaces.euclidean_space(2))
    v = variable("v", function_space(D, Q))
    q = variable("q", function_space(D, P))
    a = operator(integral(v + q, D), (v, q))
    a_h = replace(a, {D: parametrised_domain(x, D)})
    local = discretise(_reference(_transport(a_h)))
    grouped, tables = sampling.sample(apply_quadrature(local, rule))
    g = value_substitution(tables)(grouped)
    ((v_h, q_h),) = g.opened.arguments
    assert len(bind_kernel(a, g, dofs(x)).outputs) == 2
    with pytest.raises(ValueError, match="output spaces"):
        bind_kernel(a, operator(g.opened.body, (q_h, v_h)), dofs(x))
    with pytest.raises(ValueError, match="output spaces"):
        bind_kernel(a, next(iter(extract_blocks(g).values())), dofs(x))


def test_wrong_nesting(triangle):
    x, P, _, rule = triangle
    D = domain("nesting", 2, spaces.euclidean_space(2))
    v, q, r = (variable(n, function_space(D, P)) for n in "vqr")
    a = operator(integral(v + q + r, D), ((v, q), r))
    a_h = replace(a, {D: parametrised_domain(x, D)})
    local = discretise(_reference(_transport(a_h)))
    grouped, tables = sampling.sample(apply_quadrature(local, rule))
    g = value_substitution(tables)(grouped)
    u, w, z = g.bound()
    assert len(bind_kernel(a, g, dofs(x)).outputs) == 3
    with pytest.raises(ValueError, match="output spaces"):
        bind_kernel(a, operator(g.opened.body, (u, (w, z))), dofs(x))
