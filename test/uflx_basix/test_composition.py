# SPDX-License-Identifier: MIT
"""Discretise physical forms by composing the arguments with local bases."""

from functools import Placeholder as _

import basix
import pytest

from uflx import (
    algorithms,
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
from uflx.calculus import reference_integral
from uflx.geometry import parametrisation
from uflx_basix import bindings, cells, discretisation, sampling
from uflx_basix import spaces as basix_spaces
from uflx_extensions.quadrature import apply_quadrature, discrete_integral


def test_inverse_parametrisation_cancels_on_a_curved_cell():
    K = cells.cell(basix.CellType.triangle)
    D = domains.domain("D", 2, spaces.euclidean_space(2))
    f = forms.variable("f", spaces.function_space("V", K, spaces.euclidean_space()))
    u = geometry.pull_back(f, geometry.inverse(D), geometry.composition)
    assert u.domain is D
    assert u.map is geometry.inverse(D)
    assert u.law == geometry.composition

    # Choose the geometry after defining the physical field.
    X = calculus.coordinate(K)
    x = tensors.tensor((X[0] + X[0] * X[0], X[1]))
    M = parametrisation(x, D)
    field = u
    assert field.map is geometry.inverse(M.target)
    assert passes.expand_pull_backs(geometry.pull_back(field, M[0])) is f

    local_gradient = geometry.pull_back(calculus.gradient(field), M[0])
    expected = calculus.gradient(f) @ tensors.inverse(calculus.gradient(x))
    assert passes.lower(local_gradient) == passes.lower(expected)


def test_inverse_parametrisation_is_independent_of_component_law(triangle):
    K, _, M = triangle
    f = forms.variable("f", spaces.function_space("V", K, spaces.euclidean_space(2)))
    mapping = geometry.inverse(M.target)
    circulation = geometry.pull_back(f, mapping, geometry.covariant_piola)
    flux = geometry.pull_back(f, mapping, geometry.contravariant_piola)

    assert circulation.map is flux.map is mapping
    assert circulation != flux

    cell = M[0]
    for field in (circulation, flux):
        local = geometry.pull_back(field, cell)
        expected = geometry.transform_components(f, field.law, geometry.jacobian(cell))
        assert passes.expand_pull_backs(local) == passes.expand_pull_backs(expected)

    with pytest.raises(ValueError, match="inverse parametrisation"):
        geometry.pull_back(flux, cell, geometry.contravariant_piola)


def test_physical_polynomials_without_a_reference_cell():
    D = domains.domain("D", 2, spaces.euclidean_space(2))
    V = spaces.function_space("V", D, spaces.euclidean_space())
    v, u = forms.variable("v", V), forms.variable("u", V)
    a = forms.operator(calculus.integral(v * u, D), v, u)

    y = calculus.coordinate(D)
    polynomials = tensors.tensor((num(1), y[0], y[1]))
    d = forms.variable("d", spaces.euclidean_space(3))
    B = forms.operator(polynomials @ d, d)
    local = forms.compose(a, B, B)

    p, q = local.bound()
    assert p != q
    expected = calculus.integral((polynomials @ p) * (polynomials @ q), D)
    assert passes.expand_applications(local) == forms.operator(expected, p, q)

    points = forms.variable("points", spaces.euclidean_space(4, 2))
    weights = forms.variable("weights", spaces.euclidean_space(4))
    Q = discrete_integral(spaces.dual_space(V), (points, weights))
    sampled = apply_quadrature(optimisation.lower_optimised(local), Q)
    arrays = optimisation.lower_optimised(sampled)
    mass = optimisation.extract_blocks(arrays)[arrays.bound()]
    assert mass.value_shape == (3, 3)
    assert set(arrays.free_variables) == {points, weights}


def test_composition_preserves_mixed_slots_and_free_parameters():
    V = spaces.euclidean_space()
    x, y, z, c = (forms.variable(name, V) for name in "xyzc")
    a = forms.operator((x + y) * z, (x, y), z)
    B = forms.operator(c * x, x)
    C = forms.operator(x, x)
    local = forms.compose(a, (B, C), B)
    assert local.argument_spaces == ((V, V), V)
    assert tuple(f for f in local.free_variables if f.domain is None) == (c,)
    assert passes.expand_applications(local) == forms.operator((c * x + y) * (c * z), (x, y), z)

    with pytest.raises(ValueError, match="one operator"):
        forms.compose(a, B)

    with pytest.raises(ValueError, match="unary"):
        forms.compose(a, (B, C), a)

    with pytest.raises(ValueError, match="grouping"):
        forms.compose(a, B, C)


@pytest.fixture
def triangle():
    K = cells.cell(basix.CellType.triangle)
    P2 = basix.create_element(basix.ElementFamily.P, K.cell_type, 2)
    X = spaces.tensor_product_space(basix_spaces.function_space(K, P2), spaces.euclidean_space(2))
    x = forms.variable("x", X)
    return K, x, parametrisation(x)


@pytest.mark.parametrize("nonlinear", [False, True])
def test_bind_compose_apply_preserves_coefficient_sources(triangle, nonlinear):
    K, x, M = triangle
    P1, P2 = (basix.create_element(basix.ElementFamily.P, K.cell_type, i) for i in (1, 2))
    V = basix_spaces.function_space(M.target, P2)
    W = basix_spaces.function_space(M.target, P1)
    v, u = forms.variable("v", V), forms.variable("u", V)
    k = forms.variable("k", W)
    weight = k * k if nonlinear else k
    energy = calculus.gradient(u) @ calculus.gradient(v)
    a = forms.operator(reference_integral(weight * energy, M), v, u)

    # Leave k bound across both changes of representation.
    P = spaces.expansion(V)
    R = spaces.expansion(W)
    lifted = forms.compose(forms.operator(a, k), P, P, R)
    reference = optimisation.lower_optimised(lifted)

    local = discretisation.discretise(reference)
    assert [f.value_shape for f in local.bound()] == [(6,), (6,), (3,)]
    data = discretisation.dofs(k)
    result = passes.expand_applications(forms.apply(local, _, _, data))
    assert all(f.domain is K for f in reference.bound())
    assert not any(
        isinstance(e, nodes.PullBack) and isinstance(e.map, nodes.InverseMap)
        for e in algorithms.walk(reference)
    )
    B = basix_spaces.basis(V)
    direct = forms.compose(forms.operator(a, k), B, B, basix_spaces.basis(W))
    expected = forms.apply(direct, _, _, data)
    coordinates = forms.apply(basix_spaces.basis(x.space), discretisation.dofs(x))
    expected = binding.replace(expected, {x: coordinates, data: data})
    assert optimisation.optimise(result) == optimisation.lower_optimised(expected)

    integrands = spaces.function_space("I", K, spaces.euclidean_space())
    Q = discrete_integral(spaces.dual_space(integrands), basix.make_quadrature(K.cell_type, 6))
    evaluated, tables = sampling.sample(apply_quadrature(result, Q))
    fixed = binding.value_substitution(tables)(evaluated)
    kernel = bindings.bind_kernel(a, fixed)
    assert {arg.array: arg.source for arg in kernel.inputs} == {data: k, discretisation.dofs(x): x}
    assert kernel.outputs == (a.bound(),)


def test_mixed_poisson_matches_explicit_composition(triangle):
    K, x, M = triangle
    RT = basix.create_element(basix.ElementFamily.RT, K.cell_type, 1)
    DG = basix.create_element(basix.ElementFamily.P, K.cell_type, 0, discontinuous=True)
    V = basix_spaces.function_space(M.target, RT)
    Q = basix_spaces.function_space(M.target, DG)
    tau, v = forms.variable("test", (V, Q))
    sigma, u = forms.variable("trial", (V, Q))
    body = tau @ sigma + v * calculus.divergence(sigma) + calculus.divergence(tau) * u
    a = forms.operator(reference_integral(body, M), (tau, v), (sigma, u))

    P = (spaces.expansion(V), spaces.expansion(Q))
    reference = passes.lower(forms.compose(a, P, P))
    local = discretisation.discretise(reference)
    assert all(f.domain is K for f in reference.bound())

    bases = (basix_spaces.basis(V), basix_spaces.basis(Q))
    explicit = forms.compose(a, bases, bases)
    coordinates = forms.apply(basix_spaces.basis(x.space), discretisation.dofs(x))
    expected = binding.replace(explicit, {x: coordinates})
    assert optimisation.optimise(local) == optimisation.lower_optimised(expected)
    assert tuple(f for f in local.free_variables if f.domain is None) == (discretisation.dofs(x),)


def test_hermite_expands_both_the_argument_and_the_coefficient(triangle):
    K, x, M = triangle
    element = basix.create_element(basix.ElementFamily.Hermite, K.cell_type, 3)
    V = basix_spaces.function_space(M.target, element)
    v, f = forms.variable("v", V), forms.variable("f", V)
    c = forms.variable("c", spaces.euclidean_space())
    a = forms.operator(reference_integral(c * v * f, M), v)
    X, F = discretisation.dofs(x), discretisation.dofs(f)
    B = basix_spaces.basis(V, cell=M[0])
    lifted = forms.compose(forms.operator(a, f), B, B)
    local = discretisation.discretise(passes.lower(forms.apply(lifted, _, F)))

    assert {f for f in local.free_variables if f.domain is None} == {X, F, c}
    assert local.argument_spaces == (F.space,)

    # Holding the physical coefficients fixed must still vary the vertex Jacobians.
    p = forms.variable("p", F.space)
    body = c * forms.apply(B, p) * forms.apply(B, F)
    explicit = forms.operator(reference_integral(body, M), p)
    coordinates = forms.apply(basix_spaces.basis(x.space), X)
    explicit = binding.replace(explicit, {x: coordinates, F: F})
    assert optimisation.optimise(local) == optimisation.lower_optimised(explicit)


def test_functional_has_no_new_slots(triangle):
    _, x, M = triangle
    a = forms.operator(reference_integral(num(1), M))
    local = discretisation.discretise(passes.lower(a))
    assert local.argument_spaces == ()
    assert tuple(f for f in local.free_variables if f.domain is None) == (discretisation.dofs(x),)


@pytest.mark.parametrize("physical", [False, True])
def test_product_basis_preserves_factor_order_and_value_axes(physical):
    I = cells.cell(basix.CellType.interval)
    K = cells.cell((I, I))
    P1, P2 = (basix.create_element(basix.ElementFamily.P, I.cell_type, k) for k in (1, 2))
    Q1 = basix.create_element(basix.ElementFamily.P, K.cell_type, 1)
    X = spaces.tensor_product_space(basix_spaces.function_space(K, Q1), spaces.euclidean_space(2))
    x = forms.variable("x", X)
    domain = parametrisation(x).target if physical else K

    U = spaces.tensor_product_space(
        basix_spaces.function_space(I, P1), basix_spaces.function_space(I, P2)
    )
    w = forms.variable("w", spaces.tensor_product_space(U, spaces.euclidean_space(2)))
    if physical:
        T = forms.operator(geometry.pull_back(w, geometry.inverse(domain), geometry.composition), w)
    else:
        phi = geometry.Coordinates(K, calculus.coordinate(K), K.factors)
        T = forms.operator(geometry.pull_back(w, phi), w)
    V = spaces.image(T)
    v = forms.variable("v", V)
    a = forms.operator(calculus.integral(calculus.gradient(v), domain), v)

    if physical:
        a = geometry.change_variables(a, x)
    source = forms.compose(a, T) if physical else a
    local = discretisation.discretise(passes.lower(source))
    assert local.argument_spaces == (spaces.euclidean_space(2, 3, 2),)
    explicit = forms.compose(a, basix_spaces.basis(V))
    coordinates = forms.apply(basix_spaces.basis(X), discretisation.dofs(x))
    expected = binding.replace(explicit, {x: coordinates})
    assert optimisation.optimise(local) == optimisation.lower_optimised(expected)


def test_prism_coordinates_are_an_ordinary_pull_back():
    triangle = cells.cell(basix.CellType.triangle)
    interval = cells.cell(basix.CellType.interval)
    K = cells.cell((triangle, interval))
    P = basix.ElementFamily.P
    U = basix_spaces.function_space(triangle, basix.create_element(P, triangle.cell_type, 1))
    W = basix_spaces.function_space(interval, basix.create_element(P, interval.cell_type, 2))
    p = forms.variable("p", spaces.tensor_product_space(U, W))
    phi = geometry.Coordinates(K, calculus.coordinate(K), K.factors)
    T = forms.operator(geometry.pull_back(p, phi), p)
    V = spaces.image(T)

    B = basix_spaces.basis(V)
    assert B == forms.compose(T, basix_spaces.basis(p.space))
    assert B.argument_spaces == (spaces.euclidean_space(3, 3),)

    with pytest.raises(TypeError, match="physical domain"):
        geometry.pull_back(p, geometry.inverse(K), geometry.composition)


def test_restricted_expansion_uses_its_own_coefficients():
    K = cells.cell(basix.CellType.triangle)
    p = basix.create_element(basix.ElementFamily.P, K.cell_type, 1)
    V = basix_spaces.function_space(K, p)
    E = spaces.expansion(V)
    assert E is basix_spaces.basis(V)
    z = forms.variable("z", spaces.euclidean_space(2))
    R = forms.operator(tensors.tensor((num(0), z[0], z[1])), z)
    E0 = forms.compose(E, R)
    V0 = spaces.image(E0)

    with pytest.raises(ValueError, match="finite element"):
        basix_spaces.elements(V0)

    v, f = (forms.variable(name, V0) for name in ("v", "f"))
    a = forms.operator(calculus.integral(f * v, K), v)
    local = discretisation.discretise(a)
    assert local.argument_spaces == (z.space,)
    assert discretisation.dofs(f).space == z.space
    assert set(local.free_variables) == {*E.free_variables, discretisation.dofs(f)}
    assert local == passes.lower(
        forms.operator(
            calculus.integral(forms.apply(E0, discretisation.dofs(f)) * forms.apply(E0, z), K),
            z,
        )
    )


@pytest.mark.parametrize(
    "family", [basix.ElementFamily.P, basix.ElementFamily.RT, basix.ElementFamily.N1E]
)
def test_transport_as_a_field_expansion(family):
    K = cells.cell(basix.CellType.triangle)
    p = basix.create_element(basix.ElementFamily.P, K.cell_type, 1)
    X = spaces.tensor_product_space(basix_spaces.function_space(K, p), spaces.euclidean_space(2))
    M = parametrisation(forms.variable("x", X))
    element = basix.create_element(family, K.cell_type, 1)
    mapped = basix_spaces.function_space(M.target, element)
    V, law = spaces.transport(mapped)
    w = forms.variable("w", V)
    transport = forms.operator(geometry.pull_back(w, geometry.inverse(M.target), law), w)
    W = spaces.image(transport)
    assert W.value_shape == mapped.value_shape
    assert spaces.expansion(W).argument_spaces == (V,)
    assert forms.compose(spaces.expansion(W), spaces.expansion(V)) is basix_spaces.basis(mapped)


def test_discretise_leaves_declared_fields_alone():
    D = cells.cell(basix.CellType.interval)
    R = spaces.euclidean_space()
    V = spaces.function_space("V", D, R)
    c = forms.variable("c", R)
    P0 = spaces.image(forms.operator(c, c, target=V))
    u = forms.variable("u", V)
    v = forms.variable("v", P0)
    a = forms.operator(calculus.integral(u * v, D), u, v)

    local = discretisation.discretise(a)
    assert local.argument_spaces == (V, R)
    assert local is forms.compose(a, spaces.expansion(V), spaces.expansion(P0))


def test_transport_of_restricted_basis_before_choosing_coordinates():
    K = cells.cell(basix.CellType.triangle)
    P1 = basix.create_element(basix.ElementFamily.P, K.cell_type, 1)
    V = basix_spaces.function_space(K, P1)
    z = forms.variable("z", spaces.euclidean_space(2))
    R = forms.operator(tensors.tensor((num(0), z[0], z[1])), z)
    E = forms.compose(spaces.expansion(V), R)
    W = spaces.image(E)

    D = domains.domain("surface", 2, spaces.euclidean_space(3))
    w = forms.variable("w", W)
    T = forms.operator(geometry.pull_back(w, geometry.inverse(D), geometry.composition), w)
    U = spaces.image(T)
    assert spaces.transport(U) == (W, geometry.composition)

    spaces.tensor_product_space(V, spaces.euclidean_space(3))
    local = U
    physical = forms.compose(T, E)
    assert basix_spaces.basis(local) is physical
    assert discretisation.dofs(forms.variable("u", local)).space == z.space

    # The composed expansion already accepts arrays. Unwrapping its push-forward
    # as though it took a field would discard the coefficient constraint.
    direct = spaces.image(physical)
    assert spaces.transport(direct) is None
    assert basix_spaces.basis(direct) is physical
