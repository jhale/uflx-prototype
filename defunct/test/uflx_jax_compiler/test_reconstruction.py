# SPDX-License-Identifier: MIT
"""Discretise continuous fields after choosing a coordinate field and elements."""

import basix
import numpy as np
import pytest

from uflx.binding import replace
from uflx.calculus import curl, divergence, gradient, integral
from uflx.forms import (
    form,
    function,
    function_space,
    tensor_product,
    value_space,
)
from uflx.geometry import domain, facet, traces
from uflx.tensors import determinant
from uflx_basix.cells import cell
from uflx_basix.discretisation import discretise, dofs, tabulate, tabulate_blocks
from uflx_basix.facets import facet_trace, reference_facet_area_vector
from uflx_basix.reconstruction import Side, pull_back, reference_field
from uflx_basix.spaces import function_space as basis_space
from uflx_extensions.quadrature import apply_quadrature
from uflx_extensions.reference_geometry import conormal_density, div_flux, flux, grad, integrate
from uflx_jax_compiler.interpreter import trace

from ..testutil import assert_reference_only


@pytest.fixture(params=[2, 3])
def geometry(request):
    n = request.param
    D = domain("Ω", 2, n)
    K = cell(basix.CellType.triangle)
    P = basix.create_element(basix.ElementFamily.P, K.cell_type, 2)
    X = tensor_product(basis_space(K, P), value_space((n,)))
    return D, function(X, "x"), P


@pytest.mark.parametrize("family", [basix.ElementFamily.RT, basix.ElementFamily.BDM])
def test_mixed_poisson(geometry, family):
    D, x, _ = geometry
    K = x.domain
    V = function_space("V", D, x.value_shape)
    Q = function_space("Q", D, ())
    t, s = (function(V, label) for label in ("t", "s"))
    v, u = (function(Q, label) for label in ("v", "u"))
    a = form(integral(t @ s + divergence(t) * u + v * divergence(s), D), (t, v), (s, u))

    R = basix.create_element(family, K.cell_type, 2)
    DG = basix.create_element(basix.ElementFamily.P, K.cell_type, 1, discontinuous=True)
    Vh, Qh = basis_space(D, R), basis_space(D, DG)
    assert Vh.value_shape == x.value_shape
    a_h = replace(a, {V: Vh, Q: Qh})
    assert a_h.argument_spaces == ((Vh, Qh), (Vh, Qh))
    a_ref = pull_back(a_h, x)
    assert a_ref.argument_spaces[0][0].value_shape == (K.dimension,)
    local = discretise(a_ref)

    t, s = (function(basis_space(K, R), label) for label in ("t", "s"))
    v, u = (function(basis_space(K, DG), label) for label in ("v", "u"))
    f = flux(t, x) @ flux(s, x) + div_flux(t, x) * u + v * div_flux(s, x)
    expected = discretise(form(integrate(f, x), (t, v), (s, u)))
    assert local == expected
    blocks, _ = tabulate_blocks(local, rule=basix.make_quadrature(K.cell_type, 4))
    assert len(blocks) == 3
    assert_reference_only(a_ref, local, *blocks.values())


def test_compound_divergence(geometry):
    D, x, P = geometry
    K = x.domain
    V = function_space("V", D, x.value_shape)
    Q = function_space("Q", D, ())
    q, c = function(V, "q"), function(Q, "c")
    R = basix.create_element(basix.ElementFamily.RT, K.cell_type, 1)
    a = form(integral(divergence(c * q), D), q)
    spaces = {V: basis_space(D, R), Q: basis_space(D, P)}
    a_ref = pull_back(replace(a, spaces), x)
    local = discretise(a_ref)
    points, weights = basix.make_quadrature(K.cell_type, 4)
    expr, tables = tabulate(local, rule=(points, weights))
    assert_reference_only(local, expr)
    c_ref = reference_field(replace(c, spaces), K)
    coeff = dofs(c_ref)
    run = trace(expr, dofs(x), coeff, *tables)
    data = function(value_space((P.dim,)), "data")
    supplied = discretise(a_ref, coefficients={c_ref: data})
    assert data in supplied.free_functions and coeff not in supplied.free_functions

    # Integrating div(c q) cancels the Piola density for this oriented chart.
    s, t = P.points.T
    coords = np.column_stack((s, t + 0.4 * s * t, 0.3 * s * t))[:, : D.geometric_dimension]
    values = s + 2 * t
    rt = R.tabulate(1, points)
    div = rt[1, :, :, 0] + rt[2, :, :, 1]
    expected = weights @ (
        rt[0] @ np.array([1.0, 2.0]) + (points @ np.array([1.0, 2.0]))[:, None] * div
    )
    np.testing.assert_allclose(run(coords, values, *tables.values()), expected, atol=1e-6)


def test_facet_gradient(geometry):
    D, x, P = geometry
    K = x.domain
    V = function_space("V", D, ())
    u = function(V, "u")
    field = pull_back(replace(form(gradient(u), u), {V: basis_space(D, P)}), x)
    n, ds = conormal_density(x, reference_facet_area_vector(K, 0))
    edge = cell(basix.CellType.interval)

    def boundary(g, w):
        f = facet_trace((g @ n) * ds, local_facet=0, permutation=1)
        return discretise(form(integral(f, edge), w))

    local = boundary(field.opened.body, *field.opened.arguments)
    w = function(basis_space(K, P), "w")
    assert local == boundary(grad(w, x), w)
    expr, _ = tabulate(local, rule=basix.make_quadrature(edge.cell_type, 4))
    assert_reference_only(field, local, expr)


def test_poisson_and_parameter(geometry):
    D, x, P = geometry
    V = function_space("V", D, ())
    u, v = function(V, "u"), function(V, "v")
    p = function(value_space(x.value_shape), "p")
    a = form(integral((gradient(u) + p) @ gradient(v), D), v)
    spaces = {V: basis_space(D, P)}
    actual = discretise(pull_back(replace(a, spaces), x))

    w = reference_field(replace(u, spaces), x.domain)
    z = function(w.space, "z")
    expected = form(integrate((grad(w, x) + p) @ grad(z, x), x), z)
    assert actual == discretise(expected)
    assert p in actual.free_functions
    assert_reference_only(actual)


def test_invalid_discretisation(geometry):
    D, x, P = geometry
    V = function_space("V", D, ())
    u = function(V, "u")
    a = form(integral(u, D), u)
    with pytest.raises(ValueError, match="Basix space"):
        pull_back(a, x)

    Vh = basis_space(D, P)
    a_h = replace(a, {V: Vh})
    with pytest.raises(ValueError, match="Pull back"):
        discretise(a_h)

    with pytest.raises(ValueError, match="dimensions"):
        pull_back(a_h, function(basis_space(x.domain, P), "bad"))

    with pytest.raises(ValueError, match="dimension"):
        basis_space(domain("line", 1, 2), P)

    with pytest.raises(ValueError, match="one element"):
        basis_space(D, P, P)

    with pytest.raises(ValueError, match="cell type"):
        quad = basix.create_element(basix.ElementFamily.P, basix.CellType.quadrilateral, 1)
        pull_back(replace(a, {V: basis_space(D, quad)}), x)


def test_independent_components(geometry):
    D, x, P = geometry
    V = function_space("V", D, x.value_shape)
    u = function(V, "u")
    Vh = tensor_product(basis_space(D, P), V.values)
    a = form(integral(u, D), u)
    ref = pull_back(replace(a, {V: Vh}), x)
    assert ref.argument_spaces == (x.space,)
    assert_reference_only(ref, discretise(ref))


def test_curl_commutes():

    for kind in (basix.CellType.triangle, basix.CellType.tetrahedron):
        K = cell(kind)
        n = K.dimension
        D = domain("D", n, n)
        V = function_space("V", D, (n,))
        q = function(V, "q")
        P = basix.create_element(basix.ElementFamily.P, kind, 2)
        N = basix.create_element(basix.ElementFamily.N1E, kind, 1)
        x = function(tensor_product(basis_space(K, P), value_space((n,))), "x")
        actual = pull_back(replace(form(curl(q), q), {V: basis_space(D, N)}), x)
        w = function(basis_space(K, N), "w")

        expected = curl(w) / determinant(gradient(x)) if n == 2 else flux(curl(w), x)
        assert actual == form(expected, w)
        assert_reference_only(actual)


def test_boundary_trace(geometry):
    D, x, P = geometry
    F = facet("boundary", D)
    V = basis_space(D, P)
    u = function(V, "u")
    (ub,) = traces(u, F)
    a = form(integral(ub, F), u)
    side = Side(x, 0, 1)
    local = discretise(pull_back(a, (side,)))

    w = function(basis_space(x.domain, P), "w")
    _, ds = conormal_density(x, reference_facet_area_vector(x.domain, 0))
    edge = cell(basix.CellType.interval)
    f = facet_trace(w * ds, local_facet=0, permutation=1)
    parent_measure = discretise(form(integral(f, edge), w))

    rule = basix.make_quadrature(edge.cell_type, 4)
    explicit, tables = tabulate(apply_quadrature(local, rule))
    direct, _ = tabulate(local, rule=rule)
    assert explicit == direct
    assert_reference_only(local, explicit)

    # Compare the induced metric with the parent area vector on a curved edge.
    coords = np.zeros((P.dim, D.geometric_dimension))
    coords[:, :2] = P.points
    coords[:, -1] += 0.3 * P.points[:, 0] ** 2
    expected, data = tabulate(parent_measure, rule=rule)
    np.testing.assert_allclose(
        trace(explicit, dofs(x), *tables)(coords, *tables.values()),
        trace(expected, dofs(x), *data)(coords, *data.values()),
        atol=1e-6,
    )

    with pytest.raises(ValueError, match="one coordinate chart"):
        pull_back(a, (side, side))

    with pytest.raises(ValueError, match="facet sides"):
        pull_back(a, x)

    with pytest.raises(ValueError, match="Expected a facet"):
        pull_back(form(integral(u, D), u), (side,))


def test_side_coefficients(geometry):
    D, x, P = geometry
    F = facet("interface", D, D)
    V = basis_space(D, P)
    u, c = function(V, "u"), function(V, "c")
    cp, cm = traces(c, F)
    up, um = traces(u, F)
    a = form(integral(cp * up + cm * um, F), u)
    sides = (Side(x, 0, 0), Side(x, 0, 1))
    local = discretise(pull_back(a, sides))

    # Even shared coordinate data must not identify the two coefficient vectors.
    left, right = (dofs(reference_field(c, x.domain, side=i)) for i in range(2))
    assert left != right
    assert left in local.free_functions and right in local.free_functions
