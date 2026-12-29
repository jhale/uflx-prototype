# SPDX-License-Identifier: MIT
"""Discretise continuous fields after choosing a coordinate field and elements."""

import basix
import numpy as np
import pytest

from uflx.calculus import curl, divergence, gradient, integral
from uflx.forms import form, function, function_space, tensor_product, value_space
from uflx.geometry import domain
from uflx.tensors import determinant
from uflx_basix.cells import cell
from uflx_basix.discretisation import discretise, dofs, tabulate, tabulate_blocks
from uflx_basix.facets import facet_trace, reference_facet_area_vector
from uflx_basix.reconstruction import reference_field, reference_form
from uflx_basix.spaces import function_space as basis_space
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
    local = discretise(a, coordinates=x, spaces={V: R, Q: DG})

    t, s = (function(basis_space(K, R), label) for label in ("t", "s"))
    v, u = (function(basis_space(K, DG), label) for label in ("v", "u"))
    f = flux(t, x) @ flux(s, x) + div_flux(t, x) * u + v * div_flux(s, x)
    expected = discretise(form(integrate(f, x), (t, v), (s, u)))
    assert local == expected
    blocks, _ = tabulate_blocks(local, rule=basix.make_quadrature(K.cell_type, 4))
    assert len(blocks) == 3
    assert_reference_only(local, *blocks.values())


def test_compound_divergence(geometry):
    D, x, P = geometry
    K = x.domain
    V = function_space("V", D, x.value_shape)
    Q = function_space("Q", D, ())
    q, c = function(V, "q"), function(Q, "c")
    R = basix.create_element(basix.ElementFamily.RT, K.cell_type, 1)
    a = form(integral(divergence(c * q), D), q)
    spaces = {V: R, Q: P}
    local = discretise(a, coordinates=x, spaces=spaces)
    points, weights = basix.make_quadrature(K.cell_type, 4)
    expr, tables = tabulate(local, rule=(points, weights))
    assert_reference_only(local, expr)
    coeff = dofs(reference_field(c, K, P))
    run = trace(expr, dofs(x), coeff, *tables)
    data = function(value_space((P.dim,)), "data")
    supplied = discretise(a, coordinates=x, spaces=spaces, coefficients={c: data})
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
    field = reference_form(form(gradient(u), u), x, {V: P})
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
    actual = discretise(a, coordinates=x, spaces={V: P})

    w = reference_field(u, x.domain, P)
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
    with pytest.raises(ValueError, match="both"):
        discretise(a, coordinates=x)
    with pytest.raises(ValueError, match="No element"):
        discretise(a, coordinates=x, spaces={})
    with pytest.raises(ValueError, match="shapes"):
        discretise(
            a,
            coordinates=x,
            spaces={V: basix.create_element(basix.ElementFamily.RT, x.domain.cell_type, 1)},
        )
    with pytest.raises(ValueError, match="dimensions"):
        discretise(a, coordinates=function(basis_space(x.domain, P), "bad"), spaces={V: P})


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
        actual = reference_form(form(curl(q), q), x, {V: N})
        w = function(basis_space(K, N), "w")

        expected = curl(w) / determinant(gradient(x)) if n == 2 else flux(curl(w), x)
        assert actual == form(expected, w)
        assert_reference_only(actual)
