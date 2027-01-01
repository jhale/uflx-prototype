# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""One applicability decision is shared by gradients, pull-backs and contracts."""

import pytest

from uflx._src.nodes import Curl, Divergence, Gradient
from uflx._src.rules.coordinates import dual_pairing, piola_law
from uflx._src.rules.normal_form import allowed_in_core_normal_form
from uflx.algorithms import bottom_up, top_down, walk
from uflx.arithmetic import num
from uflx.binding import replace, value_substitution
from uflx.calculus import curl, directional_derivative, divergence, gradient
from uflx.domains import disjoint_union, parametrised_domain
from uflx.forms import operator, variable
from uflx.geometry import (
    composition,
    covariant_piola,
    domain_map,
    dual_law,
    jacobian,
    piola_scale,
    pull_back,
    push_forward,
    reference_components,
    reference_value,
    transformation_law,
)
from uflx.nodes import PushForward, ReferenceValue
from uflx.optimisation import lower_optimised
from uflx.passes import apply_gradients, expand_integrals, expand_pull_backs, lower
from uflx.spaces import euclidean_space, function_space, transport
from uflx.tensors import index, index_sum, inverse, transpose

from ..uflx.spaces import space
from .cells import reference_simplex


def mapped(k, n, variance, weight):
    K = reference_simplex(k)
    x = variable("x", space("piola-coordinates", K, value_shape=(n,), scalar_type="real"))
    D = parametrised_domain(x)
    f = variable("f", space("piola-field", K, value_shape=(k,)))
    return D, push_forward(f, D, transformation_law((variance,), weight))


@pytest.mark.parametrize("k,n", [(2, 2), (3, 3), (2, 3)])
def test_divergence_identity_and_noncell_reads_agree_across_passes(k, n):
    D, f = mapped(k, n, "contravariant", 1)
    e = divergence(f, D)
    assert piola_law(e) == transformation_law((), 1)
    assert apply_gradients(e) is e
    assert allowed_in_core_normal_form(e)
    out = expand_pull_backs(pull_back(e, D[0]))
    assert all(
        not isinstance(node, Divergence | PushForward | ReferenceValue) for node in walk(out)
    )
    # The identity must not differentiate the geometric Jacobian.
    assert all(not isinstance(node, Gradient) or node.expression is not f for node in walk(out))


@pytest.mark.parametrize("k,n", [(2, 2), (3, 3), (2, 3)])
def test_curl_identity_uses_intrinsic_dimension(k, n):
    D, f = mapped(k, n, "covariant", 0)
    e = curl(f, D)
    assert e.value_shape == ((3,) if k == 3 else ())
    assert piola_law(e) == transformation_law(("contravariant",) if k == 3 else (), 1)
    assert apply_gradients(e) is e
    assert allowed_in_core_normal_form(e)
    out = expand_pull_backs(pull_back(e, D[0]))
    assert all(not isinstance(node, Curl | PushForward | ReferenceValue) for node in walk(out))


def test_wrong_mapping_laws_do_not_trigger_identities():
    D, f = mapped(2, 2, "covariant", 0)
    div = divergence(f, D)
    assert piola_law(div) is None
    read = pull_back(div, D[0])
    assert expand_pull_backs(read) is read
    D, f = mapped(2, 2, "contravariant", 1)
    rot = curl(f, D)
    assert piola_law(rot) is None
    read = pull_back(rot, D[0])
    assert expand_pull_backs(read) is read


@pytest.mark.parametrize("k,n", [(2, 2), (3, 3), (2, 3)])
def test_dual_pairing_preserves_density(k, n):
    mesh, u = mapped(k, n, "contravariant", 1)
    v = push_forward(u.expression, mesh, transformation_law(("covariant",), 0))
    cell = mesh[0]

    def read(f):
        return expand_pull_backs(pull_back(f, cell))

    reference = pull_back(u.expression, mesh.source[0])
    expected = read(push_forward(reference @ reference, mesh, transformation_law((), 1)))
    assert read(u @ v) == read(v @ u) == expected
    assert read(u @ u) != expected
    assert read(v @ v) != expected

    # Sums with a common law can be paired. Mixed sums use ordinary gradients.
    assert read((u + u) @ v) == read(
        push_forward((reference + reference) @ reference, mesh, transformation_law((), 1))
    )
    mixed = pull_back(divergence(u + v, mesh), cell)
    assert expand_pull_backs(mixed) is mixed
    assert lower(mixed) == lower(pull_back(apply_gradients(mixed.expression), cell))


def test_composite_without_cell_expands_normally():
    mesh, u = mapped(2, 3, "contravariant", 1)
    expr = divergence(num(2) * u, mesh)
    assert lower(expr) == lower(apply_gradients(expr))


def test_gradient_of_composite_divergence():
    mesh, u = mapped(2, 3, "contravariant", 1)
    cell = mesh[0]
    div = divergence(num(2) * u, mesh)
    result = lower(pull_back(gradient(div, mesh), cell))
    reference = expand_pull_backs(pull_back(div, cell))
    expected = push_forward(
        gradient(reference, cell.source), mesh, transformation_law(("covariant",), 0)
    )
    assert result == lower(pull_back(expected, cell))


def test_gradient_pairing_and_index_dependent_scale():
    mesh, u = mapped(2, 3, "contravariant", 1)
    p = variable("p", space("scalar", mesh.source, value_shape=()))
    h = push_forward(p, mesh, transformation_law((), 0))
    cell = mesh[0]
    dp = gradient(pull_back(p, mesh.source[0]), cell.source)
    expected = push_forward(
        dp @ pull_back(u.expression, mesh.source[0]), mesh, transformation_law((), 1)
    )
    assert lower(pull_back(gradient(h, mesh) @ u, cell)) == lower(pull_back(expected, cell))

    # A component-dependent scale prevents contraction of the two maps.
    i = index("i")
    v = push_forward(u.expression, mesh, transformation_law(("covariant",), 0))
    weighted = index_sum((u[i] * u)[i] * v[i], i)
    assert dual_pairing(weighted, cell) is None


@pytest.mark.parametrize(
    ("derivative_op", "variance", "weight"),
    [(divergence, "contravariant", 1), (curl, "covariant", 0)],
)
def test_composite_field_reaches_cell_before_differentiation(derivative_op, variance, weight):
    mesh, u = mapped(2, 3, variance, weight)
    cell = mesh[0]
    field = u + u * num(2)
    ref = pull_back(u.expression, mesh.source[0])
    expected = push_forward(
        derivative_op(ref + ref * num(2), cell.source), mesh, transformation_law((), 1)
    )
    assert lower(pull_back(derivative_op(field, mesh), cell)) == lower(pull_back(expected, cell))


@pytest.mark.parametrize("k,n", [(2, 2), (2, 3), (3, 3)])
@pytest.mark.parametrize(
    "derivative_op,variance,weight", [(divergence, "contravariant", 1), (curl, "covariant", 0)]
)
@pytest.mark.parametrize("same_space", [False, True])
def test_piola_products_preserve_form_slots(k, n, derivative_op, variance, weight, same_space):
    mesh, u = mapped(k, n, variance, weight)
    cell = mesh[0]
    p = variable("p", euclidean_space())
    scalar = operator(p, p)
    field = u.expression
    vector = operator(field * p, p) if same_space else operator(field, field)
    mapped_vector = push_forward(vector, mesh, u.law)
    reference = pull_back(mapped_vector.expression, mesh.source[0])

    # Comparing spaces alone cannot detect a permutation of equal slots.
    for physical, local in (
        (scalar * mapped_vector, scalar * reference),
        (mapped_vector * scalar, reference * scalar),
    ):
        read = pull_back(derivative_op(physical, mesh), cell)
        result = expand_pull_backs(read)
        assert result.argument_spaces == read.argument_spaces
        local_result, _ = derivative_op(physical, mesh).expand_pullback(cell)
        assert local_result is derivative_op(local, cell.source).expand_in_gradients()


@pytest.mark.parametrize("scale_first", [False, True])
def test_dual_pairing_keeps_equal_slots_in_source_order(scale_first):
    mesh, u = mapped(2, 3, "contravariant", 1)
    cell = mesh[0]
    p = variable("p", euclidean_space())
    scale = operator(p, p)
    vector = push_forward(operator(u.expression * p, p), mesh, u.law)
    dual = push_forward(u.expression, mesh, transformation_law(("covariant",), 0))

    def scaled(v):
        return scale * v if scale_first else v * scale

    local = scaled(pull_back(vector.expression, mesh.source[0]))
    other = pull_back(dual.expression, mesh.source[0])
    for pairing, expected in (
        (scaled(vector) @ dual, local @ other),
        (dual @ scaled(vector), other @ local),
    ):
        assert dual_pairing(pairing, cell) == (expected, transformation_law((), 1))


@pytest.mark.parametrize("k,n", [(2, 2), (2, 3), (3, 3)])
@pytest.mark.parametrize("variance,weight", [("covariant", 0), ("contravariant", 1)])
def test_reference_read_cancels_only_matching_transport(k, n, variance, weight):
    mesh, u = mapped(k, n, variance, weight)
    reference = u.expression
    cell = mesh.source[0]

    def read(law):
        space = function_space("V", mesh, operator(push_forward(reference, mesh, law), reference))
        return expand_pull_backs(pull_back(reference_components(u, space), cell))

    assert read(u.law) is reference
    assert read(transformation_law((variance,), weight + 1)) is not reference
    assert read(transformation_law(dual_law(u.law)[0], weight)) is not reference


@pytest.mark.parametrize("variance, weight", [("covariant", 0), ("contravariant", 1)])
def test_composition_and_reference_components_on_a_surface(variance, weight):
    mesh, u = mapped(2, 3, variance, weight)
    V = function_space("V", mesh, operator(u, u.expression))
    field = variable("v", V)
    physical = pull_back(field, mesh)
    reference = reference_value(field)
    assert isinstance(physical, ReferenceValue)
    assert physical.law == composition
    assert physical.domain is reference.domain is mesh.source
    assert physical.value_shape == field.value_shape == (3,)
    assert reference.value_shape == (2,)

    cell = mesh.source[0]
    J = jacobian(mesh[0])
    v = pull_back(physical, cell)
    v_hat = pull_back(reference, cell)
    assert lower(v) is lower(pull_back(field, mesh[0]))
    assert expand_pull_backs(v_hat) is v_hat

    # The stored coefficients supply reference components. Substituting an
    # arbitrary physical field must instead evaluate the change of components.
    ambient = variable("a", space("ambient", mesh, (3,)))
    a = pull_back(ambient, mesh[0])
    a_hat = value_substitution({field: ambient})(v_hat)
    assert bottom_up(v_hat, lambda node: ambient if node is field else node) is a_hat
    assert top_down(v_hat, {field: ambient}.get) is a_hat

    if u.law == covariant_piola:
        expected_v = v_hat @ inverse(J)
        expected_a_hat = a @ J
    else:
        expected_v = (v_hat @ transpose(J)) / piola_scale(J)
        expected_a_hat = (a @ transpose(inverse(J))) * piola_scale(J)

    assert lower_optimised(v) is lower_optimised(expected_v)
    assert lower_optimised(a_hat) is lower_optimised(expected_a_hat)


def test_reference_read_distinguishes_substitution_from_changing_the_parametrisation():
    mesh, u = mapped(2, 3, "contravariant", 1)
    V = function_space("V", mesh, operator(u, u.expression))
    v = variable("v", V)
    x = mesh.expression
    y = variable("y", x.space)
    w = replace(v, {x: y})
    read = reference_value(v)

    assert replace(read, {x: y}) is reference_value(w)
    assert replace(read, {x: y, v: w}) is reference_value(w)

    with pytest.raises(ValueError, match="parametrised domain"):
        value_substitution({v: w})(read)


def test_reference_read_preserves_the_original_law_for_another_mapped_function():
    mesh, u = mapped(2, 3, "contravariant", 1)
    a = u.expression
    V = function_space("V", mesh, operator(push_forward(a, mesh, covariant_piola), a))
    v = variable("v", V)
    w = variable("w", function_space("V", mesh, operator(u, u.expression)))
    cell = mesh.source[0]
    read = pull_back(reference_value(v), cell)
    expected = lower_optimised(pull_back(w, mesh[0]) @ jacobian(mesh[0]))

    assert lower_optimised(value_substitution({v: w})(read)) is expected
    assert lower_optimised(directional_derivative(read, v, w)) is expected
    assert lower_optimised(pull_back(reference_value(w), cell)) is not expected


def test_reference_components_use_the_jacobian_of_the_selected_cell():
    import basix

    from uflx_basix.cells import cell

    K, L = cell(basix.CellType.triangle), cell(basix.CellType.quadrilateral)
    T = disjoint_union(K, L)
    x = variable("x", space("geometry", T, (3,), scalar_type="real"))
    mesh = parametrised_domain(x)
    w = variable("w", space("tangent", T, (2,)))
    V = function_space("V", mesh, operator(push_forward(w, mesh, covariant_piola), w))
    u = variable("u", space("ambient", mesh, (3,)))
    reference = reference_components(u, V)

    for i in (0, 1):
        expected = pull_back(u, mesh[i]) @ jacobian(mesh[i])
        assert lower_optimised(pull_back(reference, T[i])) is lower_optimised(expected)


def test_reference_value_requires_a_mapped_function():
    with pytest.raises(TypeError, match="mapped function"):
        reference_value(variable("c", euclidean_space()))


def test_point_read_of_reference_coefficients_preserves_the_evaluation_point():
    K = reference_simplex(2)
    x = variable("x", space("coordinates", K, (3,), scalar_type="real"))
    mesh = parametrised_domain(x)
    w = variable("w", space("tangent", K, (2,)))
    V = function_space("V", mesh, operator(push_forward(w, mesh, covariant_piola), w))
    f = variable("f", V)
    point = variable("p", euclidean_space(2))
    mapping = domain_map(euclidean_space(0), point, K)

    sample = pull_back(reference_value(f), mapping)
    assert lower(sample) is sample
    assert sample.value_shape == (2,)


def test_embedded_physical_round_trip_keeps_tangent_projection():
    mesh, u = mapped(2, 3, "contravariant", 1)
    target = function_space("V", mesh, operator(u, u.expression))
    v = variable("ambient", euclidean_space(3))
    projected = push_forward(reference_components(v, target), mesh, u.law)
    result = expand_pull_backs(pull_back(projected, mesh[0]))
    assert result is not v
    assert result.value_shape == (3,)


def test_reference_transport_depends_on_law_and_mesh_only():
    mesh, u = mapped(2, 3, "contravariant", 1)
    source = function_space("V", mesh, operator(u, u.expression))
    w = variable("w", space("other", mesh.source, value_shape=(2,)))
    other = function_space("W", mesh, operator(push_forward(w, mesh, u.law), w))
    field = variable("v", source)

    reference = reference_components(field, other)
    assert reference is reference_value(field)
    assert reference.coefficient_space is u.expression.space
    assert reference.value_shape == (2,)


def test_mapped_field_pullback_pairs_reference_read_with_component_law():
    mesh, u = mapped(2, 3, "contravariant", 1)
    V = function_space("V", mesh, operator(u, u.expression))
    field = variable("v", V)

    reference = pull_back(reference_value(field), mesh.source[0])
    assert field.expand_pullback(mesh[0]) == (reference, u.law)


def test_discretisation_preserves_mixed_slots_and_free_coefficients():
    import basix

    from uflx.binding import open_scope
    from uflx.calculus import integral
    from uflx_basix.discretisation import discretise, dofs
    from uflx_basix.spaces import function_space

    from .meshes import single_cell_mesh

    mesh = single_cell_mesh(basix.CellType.triangle)
    V = function_space(
        mesh, basix.create_element(basix.ElementFamily.RT, basix.CellType.triangle, 1)
    )
    v, w, f = (variable(name, V) for name in ("v", "w", "f"))
    physical = operator(integral(v @ f, mesh), (v, w))
    reference = expand_pull_backs(expand_integrals(physical))
    local, ((a, b),) = open_scope(discretise(reference))
    assert a.space == b.space == dofs(f).space
    assert a in set(walk(local)) and b not in set(walk(local))
    assert dofs(f) in set(walk(local))
    assert not any(isinstance(n, PushForward | ReferenceValue) for n in walk(local))


@pytest.mark.parametrize("k,n", [(2, 2), (2, 3), (3, 3)])
@pytest.mark.parametrize(
    "derivative_op,variance,weight", [(curl, "covariant", 0), (divergence, "contravariant", 1)]
)
def test_physical_cell_agrees_with_parametrisation_then_reference_cell(
    k, n, derivative_op, variance, weight
):
    mesh, field = mapped(k, n, variance, weight)
    for value in (field, derivative_op(field, mesh)):
        direct = pull_back(value, mesh[0])
        staged = pull_back(pull_back(value, mesh), mesh.source[0])
        assert lower(direct) is lower(staged)


def test_named_flux_combination():
    import basix

    from uflx import geometry
    from uflx.domains import domain
    from uflx_basix.cells import cell
    from uflx_basix.spaces import function_space
    from uflx_extensions.reference_geometry import div_flux

    triangle = basix.CellType.triangle
    K = cell(triangle)
    D = domain("Ω", 2, euclidean_space(2))
    V = function_space(D, basix.create_element(basix.ElementFamily.RT, triangle, 2))
    q, r = variable("q", V), variable("r", V)
    x = variable("x", space("coordinates", K, value_shape=(2,), scalar_type="real"))
    reference, law = transport(V)
    a, b = variable("a", reference), variable("b", reference)
    M = parametrised_domain(x, D)
    substitutions = {
        D: M,
        q: geometry.push_forward(a, M, law),
        r: geometry.push_forward(b, M, law),
    }
    field = (q + r * num(2)) / num(3)
    reference = (a + b * num(2)) / num(3)
    physical = replace(divergence(field), substitutions)
    local = expand_pull_backs(pull_back(physical, M[0]))
    assert apply_gradients(local) == apply_gradients(div_flux(reference, x))
