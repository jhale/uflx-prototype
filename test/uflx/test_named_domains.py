# SPDX-License-Identifier: MIT
"""Named domains distinguish fields from ambient vector parameters."""

import pytest

from uflx.binding import replace
from uflx.calculus import coordinate, curl, gradient, integral
from uflx.domains import domain, facet
from uflx.forms import operator, variable
from uflx.geometry import ambient_dimension, ambient_domain, intrinsic_dimension, normals, traces
from uflx.passes import lower
from uflx.spaces import euclidean_space, function_space

from .library import runtime_extent


def test_specialise_domain_preserves_parameter():
    R3 = euclidean_space(3)
    fluid = domain("fluid", 2, R3)
    solid = domain("solid", 2, R3)
    assert intrinsic_dimension(fluid) == 2
    assert ambient_dimension(fluid) == 3
    assert coordinate(fluid).value_shape == (3,)

    V = function_space("V", fluid, R3)
    u = variable("u", V)
    p = variable("p", R3)
    a = operator(integral(u @ p, fluid), u)
    b = replace(a, {fluid: solid})
    assert b != a
    assert b.argument_spaces == (function_space("V", solid, R3),)
    assert b.free_variables == (p,)
    assert gradient(u).value_shape == (3, 3)


def test_distinct_spaces_on_one_domain():
    D = domain("D", 2, euclidean_space(2))
    assert function_space("V", D, euclidean_space()) != function_space("Q", D, euclidean_space())
    assert function_space("V", D, euclidean_space()) is function_space("V", D, euclidean_space())


@pytest.mark.parametrize("k,n", [(-1, 2), (3, 2)])
def test_invalid_dimensions(k, n):
    with pytest.raises(ValueError, match="dimensions"):
        domain("D", k, euclidean_space(n))


@pytest.mark.parametrize(
    "ambient",
    [
        euclidean_space(),
        euclidean_space(2, 2),
        euclidean_space(3, scalar_type="complex"),
        euclidean_space(runtime_extent("n")),
    ],
)
def test_named_domain_requires_a_fixed_real_vector_space(ambient):
    with pytest.raises(ValueError, match="real vector space"):
        domain("D", 1, ambient)


def test_facet_identity_and_substitution():
    D = domain("D", 2, euclidean_space(3))
    E = domain("E", 2, euclidean_space(3))
    F = facet("F", D, D)
    G = facet("F", E, E)
    assert F.parents == (D, D)
    assert ambient_domain(F) is F.ambient is D.ambient
    assert F != G and F != facet("F", D) and F != domain("F", 1, euclidean_space(3))
    assert replace(F, {D: E}) == G
    assert intrinsic_dimension(F) == 1
    assert ambient_dimension(F) == 3

    def flux(parent, boundary):
        u = variable("u", function_space("V", parent, euclidean_space()))
        p, m = traces(gradient(u), boundary)
        n, k = normals(boundary)
        assert p != m and n != k
        assert n.space.definition is boundary.ambient
        assert all(x.domain == boundary and x.value_shape == (3,) for x in (p, m, n, k))
        return operator(integral(p @ n + m @ k, boundary), u)

    assert replace(flux(D, F), {D: E}) == flux(E, G)


def test_trace_preserves_tensor_axes_and_free_indices():
    from uflx.tensors import index

    D = domain("D", 2, euclidean_space(2))
    F = facet("F", D, D)
    w = variable("w", function_space("W", D, euclidean_space(2, 3)))
    i = index("i")
    for v in (w, w[i], w[i, 0]):
        for t in traces(v, F):
            assert t.value_shape == v.value_shape
            assert t.free_indices == v.free_indices
            assert t.domain == F


def test_facet_validation():
    D = domain("D", 2, euclidean_space(2))
    E = domain("E", 2, euclidean_space(2))
    with pytest.raises(ValueError, match="incompatible"):
        facet("F", D, domain("embedded", 2, euclidean_space(3)))

    with pytest.raises(ValueError, match="Expected a facet"):
        normals(D)

    u = variable("u", function_space("V", E, euclidean_space()))
    with pytest.raises(ValueError, match="domain"):
        traces(u, facet("F", D))

    F = facet("F", D, E)
    v = variable("v", function_space("V", D, euclidean_space()))
    p, m = traces((v, u), F)
    assert p.domain == m.domain == F

    with pytest.raises(ValueError, match="one field"):
        traces((u,), F)

    with pytest.raises(ValueError, match="domain"):
        traces((u, v), F)


def test_surface_curl_awaits_orientation():
    D = domain("surface", 2, euclidean_space(3))
    u = variable("u", function_space("V", D, euclidean_space(3)))
    rotation = curl(u)
    assert rotation.value_shape == ()
    assert lower(rotation) == rotation

    with pytest.raises(ValueError, match="ambient vector"):
        curl(variable("w", function_space("W", D, euclidean_space(2))))
