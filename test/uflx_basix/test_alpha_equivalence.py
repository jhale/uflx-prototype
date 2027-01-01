# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Metadata and DAG-sharing regressions for lexical alpha comparison."""

import pytest

from uflx.arithmetic import num
from uflx.binding import replace
from uflx.calculus import integral
from uflx.domains import parametrised_domain
from uflx.forms import apply, operator, variable
from uflx.geometry import pull_back, push_forward
from uflx.passes import expand_applications
from uflx.spaces import function_space
from uflx.tensors import component_tensor, index, tensor

from ..uflx.spaces import space
from .cells import reference_simplex


def geometry():
    K = reference_simplex(1)
    topology = K
    X = space("alpha-coordinates", topology, value_shape=(1,), scalar_type="real")
    x, y = variable("x", X), variable("y", X)
    V = space("alpha-physical", parametrised_domain(x), scalar_type="real")
    return x, y, variable("c", V)


def test_geometry_dependent_coefficient_uses_the_canonical_slot():
    x, y, c = geometry()
    left = operator(integral(c, c.domain), x)
    right = operator(integral(replace(c, {x: y}), replace(c.domain, {x: y})), y)
    assert left is right
    assert left.opened.body.expression.space.domain.expression is left.opened.arguments[0]
    assert expand_applications(apply(left, x)) is integral(c, c.domain)
    assert expand_applications(apply(left, y)) is replace(integral(c, c.domain), {x: y})


def test_form_output_domain_is_independent_of_bound_functions():
    x, y, c = geometry()
    with pytest.raises(ValueError, match="output domain depends on a bound variable"):
        operator(c - c, x)
    with pytest.raises(ValueError, match="output domain depends on a bound variable"):
        operator(c - c, (y, x))

    assert operator(c, c).domain is c.domain


def test_only_the_mesh_coordinate_slot_requires_an_unindexed_field():
    x, y, c = geometry()
    family = tensor((x, y))[index("field")]
    slot = (x, y)
    F = operator(integral(num(0), c.domain) * y[0], slot)

    for coordinates in (x, y):
        mesh = parametrised_domain(coordinates)
        assert (
            expand_applications(apply(F, (coordinates, family)))
            is integral(num(0), mesh) * family[0]
        )

    with pytest.raises(ValueError, match="domain coordinates must have no free indices"):
        apply(F, (family, y))
    with pytest.raises(ValueError, match="domain coordinates must have no free indices"):
        apply(operator(integral(num(0), c.domain) * y[0], x, y), family)


@pytest.mark.parametrize("geometry_in_label", [False, True])
def test_indexed_partial_skips_slot_completion_without_geometry_dependence(
    monkeypatch, geometry_in_label
):
    from uflx._src import application_validation

    x, y, c = geometry()
    measure = operator(integral(num(0), c.domain), x)
    label = ("coefficient", measure) if geometry_in_label else "coefficient"
    z = variable(label, x.space)
    f = operator(z[0] * x[0] * y[0], x, y)
    family = tensor((x, y))[index("field")]

    def unexpected_completion(node):
        pytest.fail("A label cannot make an indexed argument supply domain coordinates")

    monkeypatch.setattr(application_validation, "complete_slots", unexpected_completion)
    staged = apply(f, family)
    assert staged.argument_spaces == (y.space,)
    assert staged.free_indices == family.free_indices


def test_indexed_coordinates_forwarded_to_an_inner_form():
    x, y, c = geometry()
    family = tensor((x, y))[index("i")]
    measure = operator(integral(num(0), c.domain), x)
    forwarded = measure
    for _ in range(120):
        forwarded = operator(apply(forwarded, y), y)
    with pytest.raises(ValueError, match="domain coordinates must have no free indices"):
        apply(forwarded, family)

    field = operator(y[0], y)
    product = field * (measure + measure)
    assert expand_applications(apply(product, family, x)).free_indices == family.free_indices
    with pytest.raises(ValueError, match="domain coordinates must have no free indices"):
        apply(product, x, family)


def test_partial_avoids_capture_when_geometry_rebuilds_a_free_coefficient():
    x, y, c = geometry()
    D = parametrised_domain(y)
    slot = variable("c", space("alpha-physical", D, scalar_type="real"))
    fresh = variable("fresh", slot.space)
    body = integral(c, c.domain) * integral(slot, D)
    original = operator(body, x, slot)

    staged = expand_applications(apply(original, y))
    assert staged is expand_applications(apply(operator(replace(body, {slot: fresh}), x, fresh), y))

    value = num(3)
    expected = integral(slot, D) * integral(value, D)
    assert expand_applications(apply(original, y, value)) is expected
    assert expand_applications(apply(staged, value)) is expected


def test_partial_allows_a_rebuilt_name_bound_by_an_inner_form():
    x, y, c = geometry()
    D = parametrised_domain(y)
    slot = variable("c", space("alpha-physical", D, scalar_type="real"))
    inner = operator(integral(c, c.domain), c)
    value = num(3)
    body = apply(inner, value) * integral(slot, D)
    staged = expand_applications(apply(operator(body, x, slot), y))
    assert expand_applications(apply(staged, value)) is integral(value, D) * integral(value, D)


@pytest.mark.parametrize("bind_on_x", [False, True])
def test_partial_preserves_alpha_equivalence_when_coefficient_spaces_coincide(bind_on_x):
    x, y, cx = geometry()
    D = parametrised_domain(y)
    cy = variable("c", space("alpha-physical", D, scalar_type="real"))
    slot = cx if bind_on_x else cy
    inner = operator(integral(cx, cx.domain) * integral(cy, D), slot)
    fresh = variable("fresh", slot.space)
    renamed = operator(replace(integral(cx, cx.domain) * integral(cy, D), {slot: fresh}), fresh)
    two = num(2)
    outer = operator(apply(inner, two) - apply(renamed, two), x)

    coefficient, supplied = integral(cy, D), integral(two, D)
    term = supplied * coefficient if bind_on_x else coefficient * supplied
    assert expand_applications(apply(outer, y)) is term - term
    assert expand_applications(expand_applications(apply(outer, y))) is term - term


@pytest.mark.parametrize("used", [False, True])
def test_inner_parameter_space_must_be_independent_of_outer_binding(used):
    x, _, c = geometry()
    with pytest.raises(ValueError, match="argument space depends"):
        operator(operator(c if used else num(1), c), x)


@pytest.mark.parametrize("rebuild_slot", [False, True])
def test_partial_avoids_capture_in_an_unused_slots_space(rebuild_slot):
    x, y, _ = geometry()
    w = variable("w", x.space)
    M = parametrised_domain(x)
    T = operator(push_forward(w, M, ((), 0)), w)
    cx = variable("c", function_space("V", M, T))
    cy = replace(cx, {x: y})
    slot, coordinates = (cx, cy) if rebuild_slot else (cy, cx)
    mesh = parametrised_domain(pull_back(coordinates, coordinates.domain[0]))
    p = variable("p", space("pressure", mesh, scalar_type="real"))
    inner = operator(num(0), slot, p)
    renamed = operator(num(0), variable("fresh", slot.space), p)
    values = (tensor((num(2),)), num(3))

    def outer(inner_form):
        return operator(apply(inner_form, *values), x)

    staged = expand_applications(apply(outer(inner), y))
    assert staged is expand_applications(apply(outer(renamed), y))
    assert expand_applications(staged) is expand_applications(apply(outer(inner), y)) is num(0)


def test_free_identity_and_space_differences_are_preserved():
    x, _, c = geometry()
    left = operator(integral(c, c.domain), x)
    other_label = variable("another-coefficient", c.space)
    other_space = variable("c", space("another-space", c.domain, scalar_type="real"))
    assert left is not operator(integral(other_label, c.domain), x)
    assert left is not operator(integral(other_space, c.domain), x)
    # A bound name does not make arbitrary differences in parameter types equal.
    assert operator(c, c) is not operator(other_space, other_space)


def test_parameter_metadata_is_relevant_to_cache_context():
    x, y, c = geometry()
    # The same c is encountered once with x bound and once with x free.
    body = integral(c, c.domain)
    left = operator(body, x) + operator(body, y)
    right_first = operator(replace(body, {x: y}), y)
    right = right_first + operator(body, x)
    assert left is not right


def test_evaluating_coordinates_updates_enclosing_slot_heights():
    from uflx._src.binding.scope import evaluate_metadata

    x, y, c = geometry()
    i = index("axis")
    point = component_tensor(y[i], i)
    f = operator(integral(c, c.domain), c)
    evaluated = evaluate_metadata(f, {x: point})
    moved = replace(c, {x: point})
    assert evaluated is operator(integral(moved, moved.domain), moved)
    assert evaluate_metadata(evaluated, {y: x}) is replace(evaluated, {y: x})
