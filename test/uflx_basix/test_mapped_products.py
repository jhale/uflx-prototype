# SPDX-License-Identifier: MIT
"""Transport a continuous product before choosing bases for its factors."""

import basix
import pytest

from uflx import forms, geometry, optimisation, passes, spaces
from uflx.binding import occurs_in_values, replace
from uflx.calculus import coordinate, integral
from uflx.domains import domain, facet, parametrised_domain
from uflx.forms import operator, variable
from uflx.geometry import composition, contravariant_piola, covariant_piola, traces
from uflx.optimisation import lower_optimised
from uflx.spaces import euclidean_space, function_space, image, tensor_product_space
from uflx.tensors import tensor
from uflx_basix import facets, interpolation, sampling
from uflx_basix.cells import cell
from uflx_basix.discretisation import discretise, dofs
from uflx_basix.spaces import function_space as basis_space
from uflx_extensions.quadrature import apply_quadrature, discrete_integral
from uflx_extensions.reference_geometry import flux


@pytest.mark.parametrize("lower", [passes.expand_pull_backs, passes.lower])
def test_product_trace(lower):
    A, B = domain("A", 1, spaces.euclidean_space(1)), domain("B", 1, spaces.euclidean_space(1))
    U, W = function_space("U", A, euclidean_space()), function_space("W", B, euclidean_space())
    D = domain("D", 2, spaces.euclidean_space(2))
    w = variable("w", tensor_product_space(U, W))
    V = image(operator(geometry.pull_back(w, geometry.inverse(D), composition), w))
    F = facet("boundary", D)
    u, c = variable("u", V), variable("c", V)
    (trace,) = traces(u * c, F)
    a = operator(integral(trace, F), u)

    K = cell(basix.CellType.quadrilateral)
    P = basix.ElementFamily.P
    Q1 = basix.create_element(P, K.cell_type, 1)
    x = variable("x", tensor_product_space(basis_space(K, Q1), euclidean_space(2)))
    P1, P2 = (basix.create_element(P, basix.CellType.interval, i) for i in (1, 2))
    M = parametrised_domain(x, D)
    side = facets.subentity(M, dimension=1, local_entity=0, permutation=1)
    substitutions = facets.trace_substitutions(F, (side,))
    substitutions[U] = basis_space(K.factors[0], P1)
    substitutions[W] = basis_space(K.factors[1], P2)
    a_h = replace(a, substitutions)
    reference, law = spaces.transport(a_h.argument_spaces[0])
    assert law == composition
    assert reference.factors == (substitutions[U], substitutions[W])
    coefficient = replace(c, substitutions)
    assert dofs(coefficient).value_shape == (2, 3)
    edge = cell(basix.CellType.interval)
    W_star = spaces.dual_space(spaces.function_space("W", edge, spaces.euclidean_space()))
    rule = discrete_integral(W_star, basix.make_quadrature(edge.cell_type, 4))
    P = spaces.expansion(coefficient.space)
    c_hat = variable("c", reference)
    transported = replace(forms.compose(a_h, P), {coefficient: forms.apply(P, c_hat)})
    a_ref = lower(passes.expand_integrals(transported))
    local = discretise(a_ref, coefficients={c_hat: dofs(coefficient)})
    sampled = apply_quadrature(local, rule)
    evaluated, _ = sampling.sample(sampled)
    blocks = optimisation.extract_blocks(evaluated)
    (expr,) = blocks.values()
    assert expr.value_shape == (2, 3)
    assert occurs_in_values(dofs(coefficient), expr)


def test_transport_law_applies_to_whole_field():
    A, B = domain("A", 1, spaces.euclidean_space(1)), domain("B", 1, spaces.euclidean_space(1))
    U, W = function_space("U", A, euclidean_space()), function_space("W", B, euclidean_space())
    source = tensor_product_space(U, W, euclidean_space(2))
    D = domain("surface", 2, spaces.euclidean_space(3))
    law = contravariant_piola
    v = variable("v", source)
    V = image(operator(geometry.pull_back(v, geometry.inverse(D), law), v))
    assert V.value_shape == (3,)
    u = variable("u", V)

    K = cell(basix.CellType.quadrilateral)
    Q1 = basix.create_element(basix.ElementFamily.P, K.cell_type, 1)
    x = variable("x", tensor_product_space(basis_space(K, Q1), euclidean_space(3)))
    P1 = basix.create_element(basix.ElementFamily.P, basix.CellType.interval, 1)
    substitutions = {U: basis_space(A, P1), W: basis_space(B, P1)}
    field = replace(u, substitutions)
    product = tensor_product_space(basis_space(K.factors[0], P1), basis_space(K.factors[1], P1))
    p = variable("p", product)
    phi = geometry.Coordinates(K, coordinate(K), K.factors)
    W = image(operator(geometry.pull_back(p, phi), p))
    w = variable("w", tensor_product_space(W, euclidean_space(2)))
    M = parametrised_domain(x, D)
    _, field_law = spaces.transport(field.space)
    physical = geometry.pull_back(w, geometry.inverse(M), field_law)
    ref = operator(geometry.pull_back(physical, M[0]), w)
    assert w.value_shape == (2,)
    assert dofs(w).value_shape == (2, 2, 2)
    assert discretise(lower_optimised(ref)).argument_spaces == (dofs(w).space,)
    assert lower_optimised(ref) == lower_optimised(operator(flux(w, x), w))

    with pytest.raises(ValueError, match="dimensions"):
        geometry.pull_back(v, geometry.inverse(domain("volume", 3, spaces.euclidean_space(3))), law)


@pytest.mark.parametrize(
    ("family", "law"),
    [
        (basix.ElementFamily.P, composition),
        (basix.ElementFamily.N1E, covariant_piola),
        (basix.ElementFamily.RT, contravariant_piola),
    ],
)
def test_named_basis_is_mapped_reference_basis(family, law):
    D = domain("surface", 2, spaces.euclidean_space(3))
    K = cell(basix.CellType.triangle)
    element = basix.create_element(family, K.cell_type, 1)
    reference = basis_space(K, element)
    w = variable("w", reference)
    assert spaces.expansion(basis_space(D, element)) is operator(
        geometry.pull_back(w, geometry.inverse(D), law), w
    )


def test_interpolation_uses_declared_law():
    D = domain("surface", 2, spaces.euclidean_space(3))
    K = cell(basix.CellType.triangle)
    P1 = basix.create_element(basix.ElementFamily.P, K.cell_type, 1)
    RT = basix.create_element(basix.ElementFamily.RT, K.cell_type, 1)
    x = variable("x", tensor_product_space(basis_space(K, P1), euclidean_space(3)))

    # The same two reference components can represent a tangential flux
    # or a pair of scalar fields on the surface.
    X = coordinate(D)
    flux_space = basis_space(D, RT)
    w = variable("w", basis_space(K, RT))
    pair_space = image(operator(geometry.pull_back(w, geometry.inverse(D), composition), w))
    for field, space in [(X, flux_space), (tensor((X[0], X[1])), pair_space)]:
        R = function_space("R", D, euclidean_space(*field.value_shape))
        I = variable("I", spaces.linear_map_space(R, space))
        result = forms.apply(I, field)
        assert result.domain == D
        assert result.value_shape == field.value_shape
        M = parametrised_domain(x, D)
        Ih = interpolation.operator(replace(R, {D: M}), replace(space, {D: M}), M[0])
        physical = replace(result, {D: M, I: Ih})
        local = passes.expand_pull_backs(geometry.pull_back(physical, M[0]))
        assert local.value_shape == field.value_shape


def test_specialise_scalar_factor_before_or_after_adding_components():
    D = domain("plate", 2, spaces.euclidean_space(2))
    V = function_space("V", D, euclidean_space())
    plane = euclidean_space(2)
    P2 = basix.create_element(basix.ElementFamily.P, basix.CellType.triangle, 2)
    Vh = basis_space(D, P2)
    assert replace(tensor_product_space(V, plane), {V: Vh}) == tensor_product_space(Vh, plane)
