# SPDX-License-Identifier: MIT
"""Choose reference fields before discretisation or binding a form."""

import basix
import pytest

from uflx import nodes
from uflx.algorithms import walk
from uflx.binding import value_substitution
from uflx.calculus import coordinate, divergence, gradient, integral
from uflx.forms import form, function, tensor_product, value_space
from uflx.geometry import create_mesh, domain
from uflx.optimisation import lower_optimised
from uflx_basix.cells import cell
from uflx_basix.discretisation import discretise
from uflx_basix.reconstruction import pull_back
from uflx_basix.spaces import function_space
from uflx_extensions.reference_geometry import div_flux, flux, grad, integrate

from ..testutil import assert_reference_only


@pytest.fixture(params=["named", "mesh"])
def surface(request):
    K = cell(basix.CellType.triangle)
    P = basix.create_element(basix.ElementFamily.P, K.cell_type, 2)
    x = function(tensor_product(function_space(K, P), value_space((3,))), "x")
    D = domain("surface", 2, 3) if request.param == "named" else create_mesh(x)
    return D, x, P


def test_explicit_flux(surface):
    D, x, _ = surface
    K = x.domain
    R = basix.create_element(basix.ElementFamily.RT, K.cell_type, 1)
    q = function(function_space(D, R), "q")
    q_hat = function(function_space(K, R), "q_hat")
    fields = {q: q_hat}

    physical = pull_back(q, x, fields)
    div = pull_back(divergence(q), x, fields)
    assert physical.value_shape == (3,) and q_hat.value_shape == (2,)
    assert lower_optimised(physical) == lower_optimised(flux(q_hat, x))
    assert div == div_flux(q_hat, x)
    assert_reference_only(physical, div)

    r = function(q_hat.space, "r")
    assert value_substitution({q_hat: r})(div) == div_flux(r, x)


def test_explicit_poisson(surface):
    D, x, P = surface
    u, v = (function(function_space(D, P), label) for label in ("u", "v"))
    a, b = (function(function_space(x.domain, P), label) for label in ("a", "b"))
    c = function(value_space(), "c")
    energy = integral(c * (gradient(u) @ gradient(v)), D)

    local = pull_back(energy, x, {u: a, v: b})
    assert local == integrate(c * (grad(a, x) @ grad(b, x)), x)
    assert pull_back(coordinate(D), x, {}) == x
    assert_reference_only(local)
    expected = discretise(form(local, a, b))
    original = form(energy, u, v)
    if isinstance(D, nodes.Mesh):
        assert expected == discretise(original)
    else:
        assert expected == discretise(pull_back(original, x))


def test_explicit_fields_are_required_and_checked(surface):
    D, x, P = surface
    u = function(function_space(D, P), "u")
    with pytest.raises(TypeError, match="explicit reference fields"):
        pull_back(u, x)

    with pytest.raises(ValueError, match="Missing reference field"):
        pull_back(u, x, {})

    linear = basix.create_element(basix.ElementFamily.P, x.domain.cell_type, 1)
    wrong = function(function_space(x.domain, linear), "wrong")
    with pytest.raises(ValueError, match="Wrong reference space"):
        pull_back(u, x, {u: wrong})


def test_mesh_interpolation_binds_the_source():
    from uflx_basix.interpolation import interpolate

    K = cell(basix.CellType.triangle)
    P = basix.create_element(basix.ElementFamily.P, K.cell_type, 1)
    x = function(tensor_product(function_space(K, P), value_space((2,))), "x")
    mesh = create_mesh(x)
    V = function_space(mesh, P)
    u = function(V, "u")
    a, b = (function(function_space(K, P), name) for name in ("a", "b"))
    interpolant = interpolate(u, V)
    local = pull_back(interpolant, x, {u: a})
    assert a in set(walk(local)) and u not in set(walk(local))
    assert all(
        not isinstance(n, nodes.PullBack) or isinstance(n.map, nodes.DomainMap) for n in walk(local)
    )
    assert value_substitution({a: b})(local) == pull_back(interpolant, x, {u: b})


def test_surface_interpolant_preserves_flux_space():
    from uflx.forms import partial
    from uflx_basix.interpolation import interpolate

    K = cell(basix.CellType.triangle)
    P = basix.create_element(basix.ElementFamily.P, K.cell_type, 1)
    x = function(tensor_product(function_space(K, P), value_space((3,))), "x")
    mesh = create_mesh(x)
    R = basix.create_element(basix.ElementFamily.RT, K.cell_type, 1)
    V = function_space(mesh, R)
    q = function(V, "q")
    projected = interpolate(coordinate(mesh), V)

    # The interpolant is tangential and can supply a physical flux argument.
    applied = partial(form(divergence(q), q), projected)
    assert pull_back(applied, x, {}) == pull_back(divergence(projected), x, {})
