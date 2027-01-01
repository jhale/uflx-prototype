# SPDX-License-Identifier: MIT
"""Discretise physical forms by composing the arguments with local bases."""

import basix
import pytest

from uflx import binding, calculus, domains, forms, geometry, optimisation, passes, spaces, tensors
from uflx.arithmetic import num
from uflx_basix import cells, discretisation
from uflx_basix import spaces as basix_spaces
from uflx_extensions.quadrature import apply_quadrature, discrete_integral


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
    return K, x, domains.parametrised_domain(x)


def test_mixed_poisson_matches_explicit_composition(triangle):
    K, x, M = triangle
    RT = basix.create_element(basix.ElementFamily.RT, K.cell_type, 1)
    DG = basix.create_element(basix.ElementFamily.P, K.cell_type, 0, discontinuous=True)
    V = basix_spaces.function_space(M, RT)
    Q = basix_spaces.function_space(M, DG)
    tau, v = forms.variable("test", (V, Q))
    sigma, u = forms.variable("trial", (V, Q))
    body = tau @ sigma + v * calculus.divergence(sigma) + calculus.divergence(tau) * u
    a = forms.operator(calculus.integral(body, M), (tau, v), (sigma, u))

    local = discretisation.discretise(passes.lower(a))
    bases = (basix_spaces.basis(V), basix_spaces.basis(Q))
    explicit = forms.compose(a, bases, bases)
    coordinates = forms.apply(basix_spaces.basis(x.space), discretisation.dofs(x))
    expected = binding.replace(explicit, {x: coordinates})
    assert optimisation.optimise(local) == optimisation.lower_optimised(expected)
    assert tuple(f for f in local.free_variables if f.domain is None) == (discretisation.dofs(x),)


def test_hermite_expands_both_the_argument_and_the_coefficient(triangle):
    K, x, M = triangle
    element = basix.create_element(basix.ElementFamily.Hermite, K.cell_type, 3)
    V = basix_spaces.function_space(M, element)
    v, f = forms.variable("v", V), forms.variable("f", V)
    c = forms.variable("c", spaces.euclidean_space())
    a = forms.operator(calculus.integral(c * v * f, M), v)
    local = discretisation.discretise(passes.lower(a))

    X, F = discretisation.dofs(x), discretisation.dofs(f)
    assert {f for f in local.free_variables if f.domain is None} == {X, F, c}
    assert local.argument_spaces == (F.space,)

    # Holding the physical coefficients fixed must still vary the vertex Jacobians.
    B = basix_spaces.basis(V)
    p = forms.variable("p", F.space)
    body = c * forms.apply(B, p) * forms.apply(B, F)
    explicit = forms.operator(calculus.integral(body, M), p)
    coordinates = forms.apply(basix_spaces.basis(x.space), X)
    explicit = binding.replace(explicit, {x: coordinates, F: F})
    assert optimisation.optimise(local) == optimisation.lower_optimised(explicit)


def test_functional_has_no_new_slots(triangle):
    _, x, M = triangle
    a = forms.operator(calculus.integral(num(1), M))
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
    domain = domains.parametrised_domain(x) if physical else K

    U = spaces.tensor_product_space(
        basix_spaces.function_space(I, P1), basix_spaces.function_space(I, P2)
    )
    w = forms.variable("w", spaces.tensor_product_space(U, spaces.euclidean_space(2)))
    T = forms.operator(geometry.push_forward(w, domain, geometry.composition), w)
    V = spaces.function_space("V", domain, T)
    v = forms.variable("v", V)
    a = forms.operator(calculus.integral(calculus.gradient(v), domain), v)

    local = discretisation.discretise(passes.lower(a))
    assert local.argument_spaces == (spaces.euclidean_space(2, 3, 2),)
    explicit = forms.compose(a, basix_spaces.basis(V))
    coordinates = forms.apply(basix_spaces.basis(X), discretisation.dofs(x))
    expected = binding.replace(explicit, {x: coordinates})
    assert optimisation.optimise(local) == optimisation.lower_optimised(expected)


def test_restricted_expansion_uses_its_own_coefficients():
    K = cells.cell(basix.CellType.triangle)
    p = basix.create_element(basix.ElementFamily.P, K.cell_type, 1)
    V = basix_spaces.function_space(K, p)
    E = spaces.expansion(V)
    assert E is basix_spaces.basis(V)
    z = forms.variable("z", spaces.euclidean_space(2))
    R = forms.operator(tensors.tensor((num(0), z[0], z[1])), z)
    E0 = forms.compose(E, R)
    V0 = spaces.function_space("restricted", K, E0)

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
    M = domains.parametrised_domain(forms.variable("x", X))
    element = basix.create_element(family, K.cell_type, 1)
    mapped = basix_spaces.function_space(M, element)
    V, law = spaces.transport(mapped)
    w = forms.variable("w", V)
    transport = forms.operator(geometry.push_forward(w, M, law), w)
    W = spaces.function_space("W", M, transport)
    assert W.value_shape == mapped.value_shape
    assert spaces.expansion(W).argument_spaces == (V,)
    assert forms.compose(spaces.expansion(W), spaces.expansion(V)) is basix_spaces.basis(mapped)


def test_discretise_leaves_declared_fields_alone():
    D = cells.cell(basix.CellType.interval)
    R = spaces.euclidean_space()
    V = spaces.function_space("V", D, R)
    c = forms.variable("c", R)
    P0 = spaces.function_space("P0", D, forms.operator(c, c))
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
    W = spaces.function_space("W", K, E)

    D = domains.domain("surface", 2, spaces.euclidean_space(3))
    w = forms.variable("w", W)
    T = forms.operator(geometry.push_forward(w, D, geometry.composition), w)
    U = spaces.function_space("U", D, T)
    assert spaces.transport(U) == (W, geometry.composition)

    X = spaces.tensor_product_space(V, spaces.euclidean_space(3))
    M = domains.parametrised_domain(forms.variable("x", X), D)
    local = binding.replace(U, {D: M})
    physical = binding.replace(forms.compose(T, E), {D: M})
    assert basix_spaces.basis(local) is physical
    assert discretisation.dofs(forms.variable("u", local)).space == z.space

    # The composed expansion already accepts arrays. Unwrapping its push-forward
    # as though it took a field would discard the coefficient constraint.
    direct = spaces.function_space("direct", M, physical)
    assert spaces.transport(direct) is None
    assert basix_spaces.basis(direct) is physical
