# SPDX-License-Identifier: MIT
"""Choose reference fields before discretisation or binding a form."""

import basix
import pytest

from uflx import forms, geometry, nodes, passes, spaces
from uflx.algorithms import walk
from uflx.arithmetic import less_than, num
from uflx.binding import replace, value_substitution
from uflx.calculus import coordinate, curl, directional_derivative, divergence, gradient, integral
from uflx.domains import domain, parametrised_domain
from uflx.forms import operator, variable
from uflx.optimisation import lower_optimised
from uflx.spaces import euclidean_space, tensor_product_space
from uflx_basix import interpolation
from uflx_basix.cells import cell
from uflx_basix.discretisation import discretise
from uflx_basix.spaces import function_space
from uflx_extensions.reference_geometry import div_flux, flux, grad, integrate

from ..testutil import assert_reference_only


@pytest.fixture
def surface():
    K = cell(basix.CellType.triangle)
    P = basix.create_element(basix.ElementFamily.P, K.cell_type, 2)
    x = variable("x", tensor_product_space(function_space(K, P), euclidean_space(3)))
    D = domain("surface", 2, spaces.euclidean_space(3))
    return D, x, P


def test_composition_preserves_boolean_fields(surface):
    D, x, P = surface
    M = parametrised_domain(x, D)
    P = spaces.expansion(function_space(M, P))
    u_hat = variable("u", P.argument_spaces[0])
    u = forms.apply(P, u_hat)
    condition = less_than(u, num(1))
    read = geometry.pull_back(condition, M[0])
    assert read.scalar_type == "boolean"
    assert passes.lower(read) is less_than(u_hat, num(1))


@pytest.mark.parametrize("family", [basix.ElementFamily.RT, basix.ElementFamily.N1E])
def test_surface_motion_changes_physical_components(surface, family):
    D, x, _ = surface
    M = parametrised_domain(x, D)
    element = basix.create_element(family, x.domain.cell_type, 1)
    P = spaces.expansion(function_space(M, element))
    q_hat = variable("q", P.argument_spaces[0])
    q = forms.apply(P, q_hat)
    h = variable("h", x.space)

    def variation(read):
        return passes.lower(directional_derivative(read, x, h))

    physical = variation(geometry.pull_back(q, M[0]))
    assert not isinstance(physical, nodes.Zero)
    assert isinstance(variation(q_hat), nodes.Zero)


def test_explicit_flux(surface):
    D, x, _ = surface
    K = x.domain
    R = basix.create_element(basix.ElementFamily.RT, K.cell_type, 1)
    q = variable("q", function_space(D, R))
    q_hat = variable("q_hat", function_space(K, R))
    M = parametrised_domain(x, D)
    T = replace(spaces.expansion(q.space), {D: M})
    q_M = forms.apply(T, q_hat)

    physical = passes.expand_pull_backs(geometry.pull_back(q_M, M[0]))
    div = passes.expand_pull_backs(geometry.pull_back(divergence(q_M), M[0]))
    assert physical.value_shape == (3,) and q_hat.value_shape == (2,)
    assert lower_optimised(physical) == lower_optimised(flux(q_hat, x))
    assert div == passes.apply_gradients(div_flux(q_hat, x))
    assert_reference_only(physical, div)

    r = variable("r", q_hat.space)
    assert value_substitution({q_hat: r})(div) == passes.apply_gradients(div_flux(r, x))


@pytest.mark.parametrize("derivative_op", [divergence, curl])
def test_vector_derivative_by_composition(surface, derivative_op):
    """Without a commuting Piola law the derivative must use the chain rule."""
    D, x, P = surface
    vector = euclidean_space(3)
    u = variable("u", tensor_product_space(function_space(D, P), vector))
    a = variable("a", tensor_product_space(function_space(x.domain, P), vector))
    M = parametrised_domain(x, D)
    T = replace(spaces.expansion(u.space), {D: M})
    field = forms.apply(T, a)
    local = passes.lower(geometry.pull_back(derivative_op(field), M[0]))

    assert_reference_only(local)
    assert passes.lower(grad(a, x)) in set(walk(local))
    assert local.value_shape == derivative_op(u).value_shape


def test_explicit_poisson(surface):
    D, x, P = surface
    u, v = (variable(label, function_space(D, P)) for label in ("u", "v"))
    a, b = (variable(label, function_space(x.domain, P)) for label in ("a", "b"))
    c = variable("c", euclidean_space())
    energy = integral(c * (gradient(u) @ gradient(v)), D)

    M = parametrised_domain(x, D)
    T = replace(spaces.expansion(u.space), {D: M})
    substitutions = {D: M, u: forms.apply(T, a), v: forms.apply(T, b)}
    physical = replace(energy, substitutions)
    local = passes.expand_pull_backs(passes.expand_integrals(physical))
    assert local == integrate(c * (grad(a, x) @ grad(b, x)), x)
    assert passes.expand_pull_backs(geometry.pull_back(coordinate(M), M[0])) == x
    assert_reference_only(local)
    expected = discretise(operator(local, a, b))
    original = operator(energy, u, v)
    a_h = replace(original, {D: M})
    a_ref = passes.expand_pull_backs(passes.expand_integrals(forms.compose(a_h, T, T)))
    assert expected == discretise(a_ref)


def test_interpolation_binds_the_source():
    K = cell(basix.CellType.triangle)
    P = basix.create_element(basix.ElementFamily.P, K.cell_type, 1)
    x = variable("x", tensor_product_space(function_space(K, P), euclidean_space(2)))
    D = domain("Ω", 2, spaces.euclidean_space(2))
    M = parametrised_domain(x, D)
    V = function_space(M, P)
    u = variable("u", V)
    a, b = (variable(name, function_space(K, P)) for name in ("a", "b"))
    interpolant = forms.apply(interpolation.operator(V, V, M[0]), u)

    def evaluate(field):
        physical = replace(interpolant, {u: forms.apply(spaces.expansion(V), field)})
        return passes.expand_pull_backs(geometry.pull_back(physical, M[0]))

    local = evaluate(a)
    assert a in set(walk(local)) and u not in set(walk(local))
    assert all(
        not isinstance(n, nodes.PullBack) or isinstance(n.map, nodes.AbstractExpression)
        for n in walk(local)
    )
    assert value_substitution({a: b})(local) == evaluate(b)


def test_surface_interpolant_preserves_flux_space():
    from uflx.forms import apply

    K = cell(basix.CellType.triangle)
    P = basix.create_element(basix.ElementFamily.P, K.cell_type, 1)
    x = variable("x", tensor_product_space(function_space(K, P), euclidean_space(3)))
    D = domain("Γ", 2, spaces.euclidean_space(3))
    R = basix.create_element(basix.ElementFamily.RT, K.cell_type, 1)
    V = function_space(D, R)
    q = variable("q", V)
    W = spaces.function_space("W", D, spaces.euclidean_space(3))
    I = variable("I", spaces.linear_map_space(W, V))
    projected = apply(I, coordinate(D))

    # The interpolant is tangential and can supply a physical flux argument.
    applied = apply(operator(divergence(q), q), projected)
    M = parametrised_domain(x, D)
    Wh = spaces.function_space("W", M, spaces.euclidean_space(3))
    Ih = interpolation.operator(Wh, function_space(M, R), M[0])
    left = replace(applied, {D: M, I: Ih})
    right = replace(divergence(projected), {D: M, I: Ih})
    assert passes.lower(geometry.pull_back(left, M[0])) == passes.lower(
        geometry.pull_back(right, M[0])
    )

    t = variable("t", Wh)
    with pytest.raises(ValueError, match="tangen"):
        replace(applied, {D: M, I: operator(t, t)})
