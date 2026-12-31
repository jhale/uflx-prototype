# SPDX-License-Identifier: MIT
"""Transport a continuous product before choosing bases for its factors."""

import basix
import pytest

from uflx import forms
from uflx.binding import occurs_in_values, replace
from uflx.calculus import coordinate
from uflx.forms import form, function, function_space, mapped_space, tensor_product, value_space
from uflx.geometry import composition, contravariant_piola, covariant_piola, domain, facet, traces
from uflx.optimisation import lower_optimised
from uflx.tensors import tensor
from uflx_basix.cells import cell
from uflx_basix.discretisation import discretise, dofs, tabulate
from uflx_basix.interpolation import interpolate
from uflx_basix.reconstruction import Side, pull_back, reference_field
from uflx_basix.spaces import function_space as basis_space
from uflx_extensions.quadrature import apply_quadrature, discrete_integral
from uflx_extensions.reference_geometry import flux

from ..testutil import integrate


def test_product_trace():
    A, B = domain("A", 1, 1), domain("B", 1, 1)
    U, W = function_space("U", A, ()), function_space("W", B, ())
    D = domain("D", 2, 2)
    V = mapped_space(tensor_product(U, W), D, composition)
    F = facet("boundary", D)
    u, c = function(V, "u"), function(V, "c")
    (trace,) = traces(u * c, F)
    a = form(integrate(trace, F), u)

    K = cell(basix.CellType.quadrilateral)
    P = basix.ElementFamily.P
    Q1 = basix.create_element(P, K.cell_type, 1)
    x = function(tensor_product(basis_space(K, Q1), value_space((2,))), "x")
    P1, P2 = (basix.create_element(P, basix.CellType.interval, i) for i in (1, 2))
    spaces = {U: basis_space(A, P1), W: basis_space(B, P2)}
    a_h = replace(a, spaces)
    assert a_h.argument_spaces[0].reference_space.factors == (spaces[U], spaces[W])

    ref = pull_back(a_h, (Side(x, 0, 1),))
    coefficient = reference_field(replace(c, spaces), K, side=0)
    assert dofs(coefficient).value_shape == (2, 3)
    edge = cell(basix.CellType.interval)
    W_star = forms.dual_space(forms.function_space("W", edge, ()))
    rule = discrete_integral(W_star, basix.make_quadrature(edge.cell_type, 4))
    local = discretise(ref)
    sampled = apply_quadrature(local, rule)
    blocks, _ = tabulate(sampled)
    (expr,) = blocks.values()
    assert expr.value_shape == (2, 3)
    assert occurs_in_values(dofs(coefficient), expr)


def test_transport_law_applies_to_whole_field():
    A, B = domain("A", 1, 1), domain("B", 1, 1)
    U, W = function_space("U", A, ()), function_space("W", B, ())
    source = tensor_product(U, W, value_space((2,)))
    D = domain("surface", 2, 3)
    law = contravariant_piola
    V = mapped_space(source, D, law)
    assert V.value_shape == (3,)
    u = function(V, "u")

    K = cell(basix.CellType.quadrilateral)
    Q1 = basix.create_element(basix.ElementFamily.P, K.cell_type, 1)
    x = function(tensor_product(basis_space(K, Q1), value_space((3,))), "x")
    P1 = basix.create_element(basix.ElementFamily.P, basix.CellType.interval, 1)
    spaces = {U: basis_space(A, P1), W: basis_space(B, P1)}
    ref = pull_back(replace(form(u, u), spaces), x)
    w = reference_field(replace(u, spaces), K)
    assert w.value_shape == (2,)
    assert lower_optimised(ref) == lower_optimised(form(flux(w, x), w))

    with pytest.raises(ValueError, match="dimensions"):
        mapped_space(source, domain("volume", 3, 3), law)


@pytest.mark.parametrize(
    ("family", "law"),
    [
        (basix.ElementFamily.P, composition),
        (basix.ElementFamily.N1E, covariant_piola),
        (basix.ElementFamily.RT, contravariant_piola),
    ],
)
def test_named_basis_is_mapped_reference_basis(family, law):
    D = domain("surface", 2, 3)
    K = cell(basix.CellType.triangle)
    element = basix.create_element(family, K.cell_type, 1)
    reference = basis_space(K, element)
    assert basis_space(D, element) == mapped_space(reference, D, law)


def test_interpolation_uses_declared_law():
    D = domain("surface", 2, 3)
    K = cell(basix.CellType.triangle)
    P1 = basix.create_element(basix.ElementFamily.P, K.cell_type, 1)
    RT = basix.create_element(basix.ElementFamily.RT, K.cell_type, 1)
    x = function(tensor_product(basis_space(K, P1), value_space((3,))), "x")

    # The same two reference components can represent a tangential flux
    # or a pair of scalar fields on the surface.
    X = coordinate(D)
    flux_space = basis_space(D, RT)
    pair_space = mapped_space(basis_space(K, RT), D, composition)
    for field, space in [(X, flux_space), (tensor((X[0], X[1])), pair_space)]:
        result = interpolate(field, space)
        assert result.domain == D
        assert result.value_shape == field.value_shape
        assert pull_back(form(result), x).value_shape == field.value_shape


def test_specialise_scalar_factor_before_or_after_adding_components():
    D = domain("plate", 2, 2)
    V = function_space("V", D, ())
    plane = value_space((2,))
    P2 = basix.create_element(basix.ElementFamily.P, basix.CellType.triangle, 2)
    Vh = basis_space(D, P2)
    assert replace(tensor_product(V, plane), {V: Vh}) == tensor_product(Vh, plane)
