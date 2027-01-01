# SPDX-License-Identifier: MIT
"""Discretise physical forms by composing the arguments with local bases."""

import basix
import pytest

from uflx import binding, calculus, domains, forms, geometry, optimisation, passes, tensors
from uflx.arithmetic import num
from uflx_basix import cells, discretisation, spaces
from uflx_extensions.quadrature import apply_quadrature, discrete_integral


def test_physical_polynomials_without_a_reference_cell():
    D = domains.domain("D", 2, 2)
    V = forms.function_space("V", D, forms.euclidean_space())
    v, u = forms.variable(V, "v"), forms.variable(V, "u")
    a = forms.operator(calculus.integral(v * u, D), v, u)

    y = calculus.coordinate(D)
    polynomials = tensors.tensor((num(1), y[0], y[1]))
    d = forms.variable(forms.euclidean_space(3), "d")
    B = forms.operator(polynomials @ d, d)
    local = forms.compose(a, B, B)

    p, q = local.bound()
    assert p != q
    expected = calculus.integral((polynomials @ p) * (polynomials @ q), D)
    assert passes.expand_applications(local) == forms.operator(expected, p, q)

    points = forms.variable(forms.euclidean_space(4, 2), "points")
    weights = forms.variable(forms.euclidean_space(4), "weights")
    Q = discrete_integral(forms.dual_space(V), (points, weights))
    sampled = apply_quadrature(optimisation.lower_optimised(local), Q)
    arrays = optimisation.lower_optimised(sampled)
    mass = optimisation.extract_blocks(arrays)[arrays.bound()]
    assert mass.value_shape == (3, 3)
    assert set(arrays.free_variables) == {points, weights}


def test_composition_preserves_mixed_slots_and_free_parameters():
    V = forms.euclidean_space()
    x, y, z, c = (forms.variable(V, name) for name in "xyzc")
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
    X = forms.tensor_product(spaces.function_space(K, P2), forms.euclidean_space(2))
    x = forms.variable(X, "x")
    return K, x, domains.parametrised_domain(x)


def test_automatic_mixed_poisson_matches_reference_discretisation(triangle):
    K, x, M = triangle
    RT = basix.create_element(basix.ElementFamily.RT, K.cell_type, 1)
    DG = basix.create_element(basix.ElementFamily.P, K.cell_type, 0, discontinuous=True)
    V = spaces.function_space(M, RT)
    Q = spaces.function_space(M, DG)
    tau, v = forms.variable((V, Q), "test")
    sigma, u = forms.variable((V, Q), "trial")
    body = tau @ sigma + v * calculus.divergence(sigma) + calculus.divergence(tau) * u
    a = forms.operator(calculus.integral(body, M), (tau, v), (sigma, u))

    local = discretisation.discretise(a)
    expected = discretisation.discretise(passes.lower(a))
    assert optimisation.optimise(local) == optimisation.optimise(expected)
    assert tuple(f for f in local.free_variables if f.domain is None) == (discretisation.dofs(x),)


def test_hermite_expands_both_the_argument_and_the_coefficient(triangle):
    K, x, M = triangle
    element = basix.create_element(basix.ElementFamily.Hermite, K.cell_type, 3)
    V = spaces.function_space(M, element)
    v, f = forms.variable(V, "v"), forms.variable(V, "f")
    c = forms.variable(forms.euclidean_space(), "c")
    a = forms.operator(calculus.integral(c * v * f, M), v)
    local = discretisation.discretise(a)

    X, F = discretisation.dofs(x), discretisation.dofs(f)
    assert {f for f in local.free_variables if f.domain is None} == {X, F, c}
    assert local.argument_spaces == (F.space,)

    # Holding the physical coefficients fixed must still vary the vertex Jacobians.
    B = spaces.basis(V)
    p = forms.variable(F.space, "p")
    body = c * forms.apply(B, p) * forms.apply(B, F)
    explicit = forms.operator(calculus.integral(body, M), p)
    coordinates = forms.apply(spaces.basis(x.space), X)
    explicit = binding.replace(explicit, {x: coordinates, F: F})
    assert optimisation.optimise(local) == optimisation.lower_optimised(explicit)


def test_functional_has_no_new_slots(triangle):
    _, x, M = triangle
    a = forms.operator(calculus.integral(num(1), M))
    local = discretisation.discretise(a)
    assert local.argument_spaces == ()
    assert tuple(f for f in local.free_variables if f.domain is None) == (discretisation.dofs(x),)
    assert optimisation.optimise(local) == optimisation.optimise(
        discretisation.discretise(passes.lower(a))
    )


@pytest.mark.parametrize("physical", [False, True])
def test_product_basis_preserves_factor_order_and_value_axes(physical):
    I = cells.cell(basix.CellType.interval)
    K = cells.cell((I, I))
    P1, P2 = (basix.create_element(basix.ElementFamily.P, I.cell_type, k) for k in (1, 2))
    Q1 = basix.create_element(basix.ElementFamily.P, K.cell_type, 1)
    X = forms.tensor_product(spaces.function_space(K, Q1), forms.euclidean_space(2))
    x = forms.variable(X, "x")
    domain = domains.parametrised_domain(x) if physical else K

    U = forms.tensor_product(spaces.function_space(I, P1), spaces.function_space(I, P2))
    w = forms.variable(forms.tensor_product(U, forms.euclidean_space(2)), "w")
    T = forms.operator(geometry.push_forward(w, domain, geometry.composition), w)
    V = forms.function_space("V", domain, T)
    v = forms.variable(V, "v")
    a = forms.operator(calculus.integral(calculus.gradient(v), domain), v)

    local = discretisation.discretise(a)
    assert local.argument_spaces == (forms.euclidean_space(2, 3, 2),)
    expected = discretisation.discretise(passes.lower(a))
    assert optimisation.optimise(local) == optimisation.optimise(expected)


def test_restricted_expansion_uses_its_own_coefficients():
    K = cells.cell(basix.CellType.triangle)
    p = basix.create_element(basix.ElementFamily.P, K.cell_type, 1)
    V = spaces.function_space(K, p)
    E = forms.expansion(V)
    assert E is spaces.basis(V)
    z = forms.variable(forms.euclidean_space(2), "z")
    R = forms.operator(tensors.tensor((num(0), z[0], z[1])), z)
    E0 = forms.compose(E, R)
    V0 = forms.function_space("restricted", K, E0)

    with pytest.raises(ValueError, match="finite element"):
        spaces.elements(V0)

    v, f = (forms.variable(V0, name) for name in ("v", "f"))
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
    X = forms.tensor_product(spaces.function_space(K, p), forms.euclidean_space(2))
    M = domains.parametrised_domain(forms.variable(X, "x"))
    element = basix.create_element(family, K.cell_type, 1)
    mapped = spaces.function_space(M, element)
    V, law = forms.transport(mapped)
    w = forms.variable(V, "w")
    transport = forms.operator(geometry.push_forward(w, M, law), w)
    W = forms.function_space("W", M, transport)
    assert W.value_shape == mapped.value_shape
    assert forms.expansion(W).argument_spaces == (V,)
    assert forms.compose(forms.expansion(W), forms.expansion(V)) is spaces.basis(mapped)


def test_discretise_leaves_declared_fields_alone():
    D = domains.domain("D", 1, 1)
    R = forms.euclidean_space()
    V = forms.function_space("V", D, R)
    c = forms.variable(R, "c")
    P0 = forms.function_space("P0", D, forms.operator(c, c))
    u = forms.variable(V, "u")
    v = forms.variable(P0, "v")
    a = forms.operator(calculus.integral(u * v, D), u, v)

    local = discretisation.discretise(a)
    assert local.argument_spaces == (V, R)
    assert local is forms.compose(a, forms.expansion(V), forms.expansion(P0))


def test_transport_of_restricted_basis_before_choosing_coordinates():
    K = cells.cell(basix.CellType.triangle)
    P1 = basix.create_element(basix.ElementFamily.P, K.cell_type, 1)
    V = spaces.function_space(K, P1)
    z = forms.variable(forms.euclidean_space(2), "z")
    R = forms.operator(tensors.tensor((num(0), z[0], z[1])), z)
    E = forms.compose(forms.expansion(V), R)
    W = forms.function_space("W", K, E)

    D = domains.domain("surface", 2, 3)
    w = forms.variable(W, "w")
    T = forms.operator(geometry.push_forward(w, D, geometry.composition), w)
    U = forms.function_space("U", D, T)
    assert forms.transport(U) == (W, geometry.composition)

    X = forms.tensor_product(V, forms.euclidean_space(3))
    M = domains.parametrised_domain(forms.variable(X, "x"), D)
    local = binding.replace(U, {D: M})
    physical = binding.replace(forms.compose(T, E), {D: M})
    assert spaces.basis(local) is physical
    assert discretisation.dofs(forms.variable(local, "u")).space == z.space

    # The composed expansion already accepts arrays. Unwrapping its push-forward
    # as though it took a field would discard the coefficient constraint.
    direct = forms.function_space("direct", M, physical)
    assert forms.transport(direct) is None
    assert spaces.basis(direct) is physical
