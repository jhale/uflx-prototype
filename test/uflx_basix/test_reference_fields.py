# SPDX-License-Identifier: MIT
"""Reference fields after changing variables on physical cells and facets."""

import basix
import pytest

from uflx import binding, calculus, domains, forms, geometry, nodes, passes, spaces
from uflx._src.algorithms.traversal import walk_graph
from uflx._src.nodes.structure import construction_nodes
from uflx_basix import cells, discretisation, facets
from uflx_basix import spaces as fe


def assert_no_transport(a):
    graph = walk_graph((a,), lambda n: tuple(construction_nodes(n.construction_arguments)))
    assert not any(
        isinstance(node, nodes.PullBack) and isinstance(node.map, nodes.Domain) for node in graph
    )


triangle = basix.CellType.triangle
K = cells.cell(triangle)
plane = spaces.euclidean_space(2)
D = domains.domain("D", 2, plane)
P = basix.create_element(basix.ElementFamily.P, triangle, 2)
H = fe.function_space(K, P)
x = forms.variable("x", spaces.tensor_product_space(H, plane))
V = spaces.function_space("V", D, spaces.euclidean_space())


@pytest.mark.parametrize(
    "family,diff",
    [
        (basix.ElementFamily.P, calculus.gradient),
        (basix.ElementFamily.RT, calculus.divergence),
        (basix.ElementFamily.N1E, calculus.curl),
    ],
)
def test_reference_derivatives(family, diff):
    element = basix.create_element(family, triangle, 2)
    W = V if family == basix.ElementFamily.P else spaces.function_space("W", D, plane)
    u = forms.variable("u", W)
    du = diff(u)
    energy = du @ du if du.value_shape else du * du
    a = forms.operator(calculus.integral(energy, D), u)
    changed = geometry.change_variables(a, x)
    reference = fe.function_space(K, element)
    result = discretisation.reference_fields(changed, {W: reference})

    assert changed.argument_spaces == (W,)
    assert result.argument_spaces == (reference,)
    assert_no_transport(result)

    physical = fe.function_space(D, element)
    transported = forms.compose(binding.replace(a, {W: physical}), spaces.expansion(physical))
    assert passes.lower(result) is passes.lower(geometry.change_variables(transported, x))


def test_coefficient_and_argument():
    v, k = (forms.variable(label, V) for label in ("v", "k"))
    a = forms.operator(calculus.integral(k * v, D), v)
    with pytest.raises(ValueError, match="Change variables"):
        discretisation.reference_fields(a, {V: H})

    changed = geometry.change_variables(a, x)
    with pytest.raises(ValueError, match="each argument"):
        discretisation.reference_fields(changed, {})

    with pytest.raises(ValueError, match="incompatible"):
        discretisation.reference_fields(changed, {V: spaces.tensor_product_space(H, plane)})

    result = discretisation.reference_fields(changed, {V: H})
    assert result.argument_spaces == (H,)
    assert {c.space for c in result.free_variables} == {x.space, H}
    assert_no_transport(result)


def test_oriented_traces():
    F = domains.facet("F", D, D)
    T = domains.disjoint_union(K, K)
    X = spaces.tensor_product_space(fe.function_space(T, P, P), plane)
    coords = forms.variable("x", X)
    v = forms.variable("v", V)
    vp, vm = geometry.traces(v, F)
    a = forms.operator(calculus.integral(vp - vm, F), v)
    sides = tuple(
        facets.subentity(
            geometry.cell_map(D, i, coords), dimension=1, local_entity=2, permutation=i
        )
        for i in range(2)
    )
    with pytest.raises(ValueError, match="trace order"):
        discretisation.on_facet(a, sides[::-1])

    changed = discretisation.on_facet(a, sides)
    reference = discretisation.reference_fields(changed, {V: fe.function_space(T, P, P)})
    assert_no_transport(reference)
    local = discretisation.discretise(passes.lower(reference))
    assert len(local.argument_spaces[0]) == 2


def test_interpolation():
    W = spaces.tensor_product_space(V, plane)
    S = spaces.function_space("S", D, plane)
    I = forms.variable("I", spaces.linear_map_space(W, S))
    v = forms.variable("v", W)
    a = forms.operator(calculus.integral(forms.apply(I, v) @ v, D), v)
    element = basix.create_element(basix.ElementFamily.N1E, triangle, 1)
    targets = {I: fe.function_space(K, element)}
    with pytest.raises(ValueError, match="physical cell read"):
        discretisation.interpolate(a, targets)

    reduced = discretisation.interpolate(geometry.change_variables(a, x), targets)
    reference = discretisation.reference_fields(reduced, {W: spaces.tensor_product_space(H, plane)})
    assert_no_transport(reference)
    assert set(reference.free_variables) == {x, *fe.basis(targets[I]).free_variables}


def test_physical_hermite_dofs():
    element = basix.create_element(basix.ElementFamily.Hermite, triangle, 3)
    basis = fe.hermite_basis(fe.function_space(K, element), geometry.cell_map(D, 0, x))
    assert_no_transport(basis)
    assert basis.argument_spaces == (spaces.euclidean_space(10),)
