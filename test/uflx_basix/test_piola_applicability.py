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
from uflx.calculus import curl, directional_derivative, divergence, gradient, reference_integral
from uflx.domains import disjoint_union
from uflx.forms import apply, compose, operator, variable
from uflx.geometry import (
    Coordinates,
    covariant_piola,
    jacobian,
    parametrisation,
    piola_scale,
    pull_back,
    transform_components,
    transformation_law,
)
from uflx.geometry import inverse as inverse_map
from uflx.nodes import InverseMap, PullBack
from uflx.optimisation import lower_optimised
from uflx.passes import apply_gradients, expand_pull_backs, lower
from uflx.spaces import euclidean_space, expansion, image, transport
from uflx.tensors import index, index_sum, inverse, transpose

from ..uflx.spaces import space
from .cells import reference_simplex


def mapped(k, n, variance, weight):
    K = reference_simplex(k)
    x = variable("x", space("piola-coordinates", K, value_shape=(n,), scalar_type="real"))
    D = parametrisation(x)
    f = variable("f", space("piola-field", K, value_shape=(k,)))
    return D, pull_back(f, inverse_map(D.target), transformation_law((variance,), weight))


@pytest.mark.parametrize("k,n", [(2, 2), (3, 3), (2, 3)])
def test_divergence_identity_and_noncell_reads_agree_across_passes(k, n):
    D, f = mapped(k, n, "contravariant", 1)
    e = divergence(f, D.target)
    assert piola_law(e) == transformation_law((), 1)
    assert apply_gradients(e) is e
    assert allowed_in_core_normal_form(e)
    out = expand_pull_backs(pull_back(e, D[0]))
    assert all(not isinstance(node, Divergence | PullBack) for node in walk(out))
    # The identity must not differentiate the geometric Jacobian.
    assert all(not isinstance(node, Gradient) or node.expression is not f for node in walk(out))


@pytest.mark.parametrize("k,n", [(2, 2), (3, 3), (2, 3)])
def test_curl_identity_uses_intrinsic_dimension(k, n):
    D, f = mapped(k, n, "covariant", 0)
    e = curl(f, D.target)
    assert e.value_shape == ((3,) if k == 3 else ())
    assert piola_law(e) == transformation_law(("contravariant",) if k == 3 else (), 1)
    assert apply_gradients(e) is e
    assert allowed_in_core_normal_form(e)
    out = expand_pull_backs(pull_back(e, D[0]))
    assert all(not isinstance(node, Curl | PullBack) for node in walk(out))


def test_wrong_mapping_laws_do_not_trigger_identities():
    D, f = mapped(2, 2, "covariant", 0)
    div = divergence(f, D.target)
    assert piola_law(div) is None
    read = pull_back(div, D[0])
    assert expand_pull_backs(read) is read
    D, f = mapped(2, 2, "contravariant", 1)
    rot = curl(f, D.target)
    assert piola_law(rot) is None
    read = pull_back(rot, D[0])
    assert expand_pull_backs(read) is read


@pytest.mark.parametrize("k,n", [(2, 2), (3, 3), (2, 3)])
def test_dual_pairing_preserves_density(k, n):
    mesh, u = mapped(k, n, "contravariant", 1)
    v = pull_back(u.expression, inverse_map(mesh.target), transformation_law(("covariant",), 0))
    cell = mesh[0]

    def read(f):
        return expand_pull_backs(pull_back(f, cell))

    reference = pull_back(u.expression, mesh.source[0])
    expected = read(
        pull_back(reference @ reference, inverse_map(mesh.target), transformation_law((), 1))
    )
    assert read(u @ v) == read(v @ u) == expected
    assert read(u @ u) != expected
    assert read(v @ v) != expected

    # Sums with a common law can be paired. Mixed sums use ordinary gradients.
    assert read((u + u) @ v) == read(
        pull_back(
            (reference + reference) @ reference, inverse_map(mesh.target), transformation_law((), 1)
        )
    )
    mixed = pull_back(divergence(u + v, mesh.target), cell)
    assert expand_pull_backs(mixed) is mixed
    assert lower(mixed) == lower(pull_back(apply_gradients(mixed.expression), cell))


def test_composite_without_cell_expands_normally():
    mesh, u = mapped(2, 3, "contravariant", 1)
    expr = divergence(num(2) * u, mesh.target)
    assert lower(expr) == lower(apply_gradients(expr))


def test_gradient_of_composite_divergence():
    mesh, u = mapped(2, 3, "contravariant", 1)
    cell = mesh[0]
    div = divergence(num(2) * u, mesh.target)
    result = lower(pull_back(gradient(div, mesh.target), cell))
    reference = expand_pull_backs(pull_back(div, cell))
    expected = pull_back(
        gradient(reference, cell.source),
        inverse_map(mesh.target),
        transformation_law(("covariant",), 0),
    )
    assert result == lower(pull_back(expected, cell))


def test_gradient_pairing_and_index_dependent_scale():
    mesh, u = mapped(2, 3, "contravariant", 1)
    p = variable("p", space("scalar", mesh.source, value_shape=()))
    h = pull_back(p, inverse_map(mesh.target), transformation_law((), 0))
    cell = mesh[0]
    dp = gradient(pull_back(p, mesh.source[0]), cell.source)
    expected = pull_back(
        dp @ pull_back(u.expression, mesh.source[0]),
        inverse_map(mesh.target),
        transformation_law((), 1),
    )
    assert lower(pull_back(gradient(h, mesh.target) @ u, cell)) == lower(pull_back(expected, cell))

    # A component-dependent scale prevents contraction of the two maps.
    i = index("i")
    v = pull_back(u.expression, inverse_map(mesh.target), transformation_law(("covariant",), 0))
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
    expected = pull_back(
        derivative_op(ref + ref * num(2), cell.source),
        inverse_map(mesh.target),
        transformation_law((), 1),
    )
    assert lower(pull_back(derivative_op(field, mesh.target), cell)) == lower(
        pull_back(expected, cell)
    )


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
    mapped_vector = pull_back(vector, inverse_map(mesh.target), u.law)
    reference = pull_back(mapped_vector.expression, mesh.source[0])

    # Comparing spaces alone cannot detect a permutation of equal slots.
    for physical, local in (
        (scalar * mapped_vector, scalar * reference),
        (mapped_vector * scalar, reference * scalar),
    ):
        read = pull_back(derivative_op(physical, mesh.target), cell)
        result = expand_pull_backs(read)
        assert result.argument_spaces == read.argument_spaces
        local_result, _ = derivative_op(physical, mesh.target).expand_pullback(cell)
        assert local_result is derivative_op(local, cell.source).expand_in_gradients()


@pytest.mark.parametrize("scale_first", [False, True])
def test_dual_pairing_keeps_equal_slots_in_source_order(scale_first):
    mesh, u = mapped(2, 3, "contravariant", 1)
    cell = mesh[0]
    p = variable("p", euclidean_space())
    scale = operator(p, p)
    vector = pull_back(operator(u.expression * p, p), inverse_map(mesh.target), u.law)
    dual = pull_back(u.expression, inverse_map(mesh.target), transformation_law(("covariant",), 0))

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
def test_inverse_component_map(k, n, variance, weight):
    mesh, u = mapped(k, n, variance, weight)
    J = jacobian(mesh[0])
    v = variable("v", space("ambient", mesh.target, (n,)))
    physical = pull_back(v, mesh[0])
    reference = transform_components(physical, u.law, J, inverse_map=True)
    assert physical.value_shape == (n,)
    assert reference.value_shape == (k,)
    if u.law == covariant_piola:
        expected = physical @ J
    else:
        expected = (physical @ transpose(inverse(J))) * piola_scale(J)

    assert lower_optimised(reference) is lower_optimised(expected)
    assert value_substitution({v: u})(reference) is transform_components(
        pull_back(u, mesh[0]), u.law, J, inverse_map=True
    )
    assert bottom_up(reference, lambda e: u if e is v else e) is top_down(reference, {v: u}.get)


@pytest.mark.parametrize("variance, weight", [("covariant", 0), ("contravariant", 1)])
def test_composition_and_components_on_a_surface(variance, weight):
    mesh, u = mapped(2, 3, variance, weight)
    V = image(operator(u, u.expression))
    field = variable("v", V)
    read = operator(pull_back(field, mesh[0]), field)
    transported = compose(read, expansion(V))
    assert transported.argument_spaces == (u.expression.space,)
    assert transported.value_shape == (3,)
    J = jacobian(mesh[0])
    v = u.expression
    expected = v @ inverse(J) if u.law == covariant_piola else (v @ transpose(J)) / piola_scale(J)
    assert lower_optimised(transported) is lower_optimised(operator(expected, v))


def test_cell_read_distinguishes_substitution_from_changing_the_parametrisation():
    mesh, u = mapped(2, 3, "contravariant", 1)
    x = mesh.expression
    y = variable("y", x.space)
    w = replace(u, {x: y})
    read = pull_back(u, mesh[0])
    assert w is u
    expected = pull_back(u, parametrisation(y, mesh.target)[0])
    assert replace(read, {x: y}) is expected
    assert replace(read, {x: y, u: w}) is expected
    assert value_substitution({u: w})(read) is read


def test_inverse_map_preserves_its_law_under_substitution_and_differentiation():
    mesh, u = mapped(2, 3, "contravariant", 1)
    v = variable("v", space("ambient", mesh.target, (3,)))
    J = jacobian(mesh[0])
    read = transform_components(pull_back(v, mesh[0]), covariant_piola, J, inverse_map=True)
    expected = lower_optimised(pull_back(u, mesh[0]) @ J)
    assert lower_optimised(value_substitution({v: u})(read)) is expected
    assert lower_optimised(directional_derivative(read, v, u)) is expected
    assert lower_optimised(u.expression) is not expected


def test_inverse_map_uses_the_jacobian_of_the_selected_cell():
    import basix

    from uflx_basix.cells import cell

    K, L = cell(basix.CellType.triangle), cell(basix.CellType.quadrilateral)
    T = disjoint_union(K, L)
    x = variable("x", space("geometry", T, (3,), scalar_type="real"))
    mesh = parametrisation(x)
    u = variable("u", space("ambient", mesh.target, (3,)))
    for i in (0, 1):
        physical = pull_back(u, mesh[i])
        reference = transform_components(
            physical, covariant_piola, jacobian(mesh[i]), inverse_map=True
        )
        assert reference.domain is T[i].source
        assert lower_optimised(reference) is lower_optimised(physical @ jacobian(mesh[i]))


def test_point_read_preserves_the_evaluation_point():
    mesh, u = mapped(2, 3, "covariant", 0)
    point = variable("p", euclidean_space(2))
    mapping = Coordinates(euclidean_space(0), point, mesh.source)
    sample = pull_back(u.expression, mapping)
    assert lower(sample) is sample
    assert sample.value_shape == (2,)


def test_embedded_physical_round_trip_keeps_tangent_projection():
    mesh, u = mapped(2, 3, "contravariant", 1)
    v = variable("ambient", euclidean_space(3))
    reference = transform_components(v, u.law, jacobian(mesh[0]), inverse_map=True)
    projected = pull_back(reference, inverse_map(mesh.target), u.law)
    result = expand_pull_backs(pull_back(projected, mesh[0]))
    assert result is not v
    assert result.value_shape == (3,)


def test_discretisation_preserves_mixed_slots_and_free_coefficients():
    import basix

    from uflx.binding import open_scope
    from uflx_basix.discretisation import discretise, dofs
    from uflx_basix.spaces import function_space

    from .meshes import single_cell_mesh

    mesh = single_cell_mesh(basix.CellType.triangle)
    V = function_space(
        mesh.target, basix.create_element(basix.ElementFamily.RT, basix.CellType.triangle, 1)
    )
    v, w, f = (variable(name, V) for name in ("v", "w", "f"))
    physical = operator(reference_integral(v @ f, mesh), (v, w))
    P = expansion(V)
    f_hat = variable("f", P.argument_spaces[0])
    lifted = value_substitution({f: apply(P, f_hat)})(compose(physical, (P, P)))
    reference = expand_pull_backs(lifted)
    local, ((a, b),) = open_scope(discretise(reference, coefficients={f_hat: dofs(f)}))
    assert a.space == b.space == dofs(f).space
    assert a in set(walk(local)) and b not in set(walk(local))
    assert dofs(f) in set(walk(local))
    assert not any(isinstance(n, PullBack) and isinstance(n.map, InverseMap) for n in walk(local))


@pytest.mark.parametrize("k,n", [(2, 2), (2, 3), (3, 3)])
@pytest.mark.parametrize(
    "derivative_op,variance,weight", [(curl, "covariant", 0), (divergence, "contravariant", 1)]
)
def test_physical_cell_agrees_with_composed_operator(k, n, derivative_op, variance, weight):
    mesh, field = mapped(k, n, variance, weight)
    P = operator(field, field.expression)
    v = variable("v", image(P))
    # A declared field has no implicit choice of reference coefficients.
    read = pull_back(v, mesh[0])
    assert expand_pull_backs(read) is read
    assert piola_law(derivative_op(v, mesh.target)) is None
    assert piola_law(derivative_op(field, mesh.target)) is not None

    for op in (lambda f: f, lambda f: derivative_op(f, mesh.target)):
        direct = operator(pull_back(op(field), mesh[0]), field.expression)
        staged = compose(operator(pull_back(op(v), mesh[0]), v), P)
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
    M = parametrisation(x, D)
    substitutions = {
        q: geometry.pull_back(a, geometry.inverse(M.target), law),
        r: geometry.pull_back(b, geometry.inverse(M.target), law),
    }
    field = (q + r * num(2)) / num(3)
    reference = (a + b * num(2)) / num(3)
    physical = replace(divergence(field), substitutions)
    local = expand_pull_backs(pull_back(physical, M[0]))
    assert apply_gradients(local) == apply_gradients(div_flux(reference, x))
