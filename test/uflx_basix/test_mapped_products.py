# SPDX-License-Identifier: MIT
"""Transport a continuous product before choosing bases for its factors."""

import basix
import pytest

from uflx.binding import occurs_in_values, replace
from uflx.calculus import integral
from uflx.forms import form, function, function_space, mapped_space, tensor_product, value_space
from uflx.geometry import domain, facet, traces, transformation_law
from uflx.optimisation import lower_optimised
from uflx_basix.cells import cell
from uflx_basix.discretisation import discretise, dofs, tabulate
from uflx_basix.reconstruction import Side, pull_back, reference_field
from uflx_basix.spaces import function_space as basis_space
from uflx_extensions.reference_geometry import flux


def test_product_trace():
    A, B = domain("A", 1, 1), domain("B", 1, 1)
    U, W = function_space("U", A, ()), function_space("W", B, ())
    D = domain("D", 2, 2)
    V = mapped_space(tensor_product(U, W), D, transformation_law((), 0))
    F = facet("boundary", D)
    u, c = function(V, "u"), function(V, "c")
    (trace,) = traces(u * c, F)
    a = form(integral(trace, F), u)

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
    rule = basix.make_quadrature(basix.CellType.interval, 4)
    expr, _ = tabulate(discretise(ref), rule=rule)
    assert expr.value_shape == (2, 3)
    assert occurs_in_values(dofs(coefficient), expr)


def test_transport_law_applies_to_whole_field():
    A, B = domain("A", 1, 1), domain("B", 1, 1)
    U, W = function_space("U", A, ()), function_space("W", B, ())
    source = tensor_product(U, W, value_space((2,)))
    D = domain("surface", 2, 3)
    law = transformation_law(("contravariant",), 1)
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
