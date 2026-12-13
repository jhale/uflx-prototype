"""Differentiation can see a moving position while ordinary substitution holds it fixed."""

import pytest

from uflx.algorithms import (
    alpha_equivalent,
    at_point,
    depends_on,
    expression_operands,
    occurs,
    occurs_in_values,
    substitute_values,
)
from uflx.arithmetic import conditional, less_than
from uflx.calculus import directional_derivative, gradient
from uflx.forms import apply, form, function
from uflx.geometry import domain_map, euclidean_space, pull_back
from uflx.nodes import Integer, Zero
from uflx.passes import expand_applications, lower
from uflx.tensors import index, tensor

from .spaces import space

point = euclidean_space((0,))
plane = euclidean_space((2,))
a, b, h = (function(plane, name) for name in "abh")
V = space("field", plane, scalar_type="real")
u, q = (function(V, name) for name in "uq")


def sample(field, position):
    return pull_back(field, domain_map(point, position, plane))


def test_position_is_read_only_by_the_differential_and_construction_walks():
    e = sample(u, a)
    assert expression_operands(e) == [u]
    assert occurs(a, e) and depends_on(a, e) and not occurs_in_values(a, e)
    assert substitute_values(e, {a: b}) is e
    assert at_point(e, {a: b}) is sample(u, b)
    # An occurrence inside an identity label must stay invisible to all walks.
    labelled = function(V, ("field", a))
    assert not depends_on(a, sample(labelled, b))


def test_simultaneous_variation_at_an_explicit_point():
    e = sample(u, a)
    v = function(V, "v")
    d = directional_derivative(e, (u, a), (v, b), (q, h))
    expected = sample(q, b) + sample(gradient(v, plane), b) @ h
    assert alpha_equivalent(lower(d), lower(expected))
    assert alpha_equivalent(lower(directional_derivative(e, u, q)), sample(q, a))


def test_position_substitution_avoids_capture_in_an_enclosing_form():
    # b is a vector argument. The supplied point b must remain free.
    original = form(sample(u, a) * b[0], (b,))
    result = at_point(original, {a: b})
    (fresh,) = result.arguments
    assert fresh != b
    assert result.expression is sample(u, b) * fresh[0]
    assert depends_on(b, result) and not depends_on(fresh, result)


def test_tensor_field_preserves_value_axes_and_direction_family():
    f = function(space("matrix", plane, (2, 3), "real"), "f")
    i = index("i")
    directions = tensor((h, b))
    direction = tensor((directions[i, 0], directions[i, 1]))
    d = lower(directional_derivative(sample(f, a), a, direction))
    assert d.value_shape == (2, 3)
    assert d.free_indices == ((i, 2),)


def test_factorwise_evaluation_still_requires_geometry_preparation():
    line = euclidean_space((1,))
    f = function(space("product", (plane, line), scalar_type="real"), "f")
    with pytest.raises(ValueError, match="unresolved geometry"):
        lower(directional_derivative(sample(f, a), a, h))


def test_moving_predicate_is_evaluated_at_the_point_without_a_tangent():
    def select(position, first, second):
        return conditional(less_than(sample(u, position), Integer(0)), first, second)

    e = select(a, sample(u, a), sample(q, a))
    expected = select(b, sample(gradient(u, plane), b) @ h, sample(gradient(q, plane), b) @ h)
    assert alpha_equivalent(lower(directional_derivative(e, a, b, h)), lower(expected))


def test_application_supplies_only_the_branches_and_numerator():
    predicate = less_than(sample(u, a), Integer(0))
    f = form(sample(u, a), (u,))
    g = conditional(predicate, f, f / Integer(2))
    value = sample(q, a)
    assert expand_applications(apply(g, (q,))) is conditional(predicate, value, value / Integer(2))


def test_zero_family_exposes_indices_and_preserves_argument_spaces():
    i = index("i")
    z = Zero((), ((i, 2),), (plane,), "real")
    assert occurs_in_values(i, z) and depends_on(i, z)
    assert substitute_values(z, {i: 0}) is Zero((), (), (plane,), "real")
    assert not occurs_in_values(plane, z)
    assert substitute_values(z, {plane: point}) is z
