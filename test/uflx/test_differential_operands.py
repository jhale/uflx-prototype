"""Occurrence, substitution and differentiation agree on evaluation operands."""

from uflx._src.algorithms.occurrence import occurs_in_metadata
from uflx.algorithms import (
    alpha_equivalent,
    expression_operands,
    occurs,
    occurs_in_values,
    operands,
    substitute_values,
)
from uflx.arithmetic import conditional, less_than
from uflx.calculus import coordinate, directional_derivative, gradient
from uflx.forms import apply, dual_space, form, function
from uflx.geometry import domain_map, euclidean_space, pull_back
from uflx.nodes import Integer, Zero
from uflx.passes import apply_derivatives, expand_applications, lower
from uflx.tensors import index, index_sum, tensor

from .spaces import space

point = euclidean_space((0,))
plane = euclidean_space((2,))
a, b, h = (function(plane, name) for name in "abh")
V = space("field", plane, scalar_type="real")
u, q = (function(V, name) for name in "uq")


def test_supply_explicit_form_before_differentiating_its_application():
    R = space("scalar", None, scalar_type="real")
    x, w, dx = (function(R, name) for name in ("x", "w", "dx"))
    operator = function(dual_space(R), "operator")
    derivative = directional_derivative(apply(operator, (x,)), x, dx)
    assert apply_derivatives(derivative) is apply(operator, (dx,))

    quadratic = form(w * w, (w,))
    expr = apply(form(derivative, (operator,)), (quadratic,))
    expected = dx * x + x * dx
    for candidate in (expr, expand_applications(expr)):
        assert apply_derivatives(candidate) is expected
        assert lower(candidate) is lower(expected)


def sample(field, position):
    return pull_back(field, domain_map(point, position, plane))


def test_operand_walk_includes_the_position_but_preserves_types_and_labels():
    e = sample(u, a)
    assert operands(e) == [u, e.map]
    assert operands(e.map) == [a]
    assert expression_operands(e) == [u]
    assert expression_operands(e.map) == []
    assert occurs(a, e) and occurs_in_values(a, e)
    assert not occurs_in_metadata(a, e)
    assert occurs_in_values(a, e.map)
    assert substitute_values(e.map, {a: b}) is sample(u, b).map
    assert occurs_in_metadata(plane, e) and not occurs_in_values(plane, e)
    assert substitute_values(e, {a: b}) is sample(u, b)
    assert substitute_values(e, {plane: point}) is e
    labelled = function(V, ("field", a))
    assert not occurs_in_values(a, sample(labelled, b))
    assert substitute_values(sample(labelled, a), {a: b}) is sample(labelled, b)


def test_one_substitution_updates_field_and_position_simultaneously():
    e = sample(u, a)
    assert substitute_values(e, {u: q, a: b, b: h}) is sample(q, b)
    assert substitute_values(e, {e.map: domain_map(point, h, plane), a: b}) is sample(u, h)


def test_bound_position_is_protected_but_the_derivative_point_is_free():
    e = sample(u, a)
    bound = form(e, (a,))
    assert not occurs_in_values(a, bound)
    assert substitute_values(bound, {a: b}) is bound
    d = directional_derivative(e, a, a, h)
    assert substitute_values(d, {a: b}) is directional_derivative(e, a, b, h)


def test_index_selection_reaches_a_position_and_preserves_its_binder():
    i = index("i")
    positions = tensor((a, b))
    location = tensor((positions[i, 0], positions[i, 1]))
    e = sample(u, location)
    assert occurs_in_values(i, e)
    assert substitute_values(e, {i: 0}) is sample(u, substitute_values(location, {i: 0}))

    bound = index_sum(e, (i,))
    assert not occurs_in_values(i, bound)
    assert substitute_values(bound, {i: 0}) is bound


def test_position_is_an_operand_even_when_the_field_is_spatially_constant():
    e = sample(Integer(1), a)
    assert occurs_in_values(a, e)
    assert substitute_values(e, {a: b}) is sample(Integer(1), b)
    assert lower(directional_derivative(e, a, b, h)) is Zero((), (), (), "real")
    assert lower(directional_derivative(sample(a[0], a), a, b, h)) is h[0]


def test_coordinate_sample_and_composition_reduce_before_differentiating():
    x = coordinate(plane)
    assert apply_derivatives(directional_derivative(sample(x[0], a), a, b, h)) is h[0]
    translated = pull_back(u, domain_map(plane, x + a, plane))
    # Both the inner translation and the outer position vary.
    e = sample(translated, a)
    expected = sample(gradient(u, plane), b + b) @ (h + h)
    assert alpha_equivalent(lower(directional_derivative(e, a, b, h)), lower(expected))


def test_simultaneous_variation_at_an_explicit_point():
    e = sample(u, a)
    v = function(V, "v")
    d = directional_derivative(e, (u, a), (v, b), (q, h))
    expected = sample(q, b) + sample(gradient(v, plane), b) @ h
    assert alpha_equivalent(lower(d), lower(expected))
    assert alpha_equivalent(lower(directional_derivative(e, u, q)), sample(q, a))


def test_vary_an_indexed_observation_before_or_after_binding_the_field():
    W = space("vector", plane, (2,), "real")
    w, v = (function(W, name) for name in "wv")
    i, j = index("i"), index("j")
    observation = form(sample(w[i], a), (w,))
    variation = directional_derivative(observation, a, b, h)

    assert operands(w[i]) == [w, i]
    assert expression_operands(w[i]) == [w]
    assert variation.argument_spaces == (W,)
    assert variation.free_indices == ((i, 2),)
    G = sample(gradient(v, plane), b)
    expected = lower(index_sum(G[..., j] * h[j], (j,))[i])
    assert alpha_equivalent(lower(apply(variation, (v,))), expected)
    applied = apply(observation, (v,))
    assert alpha_equivalent(lower(directional_derivative(applied, a, b, h)), expected)


def test_position_substitution_avoids_capture_in_an_enclosing_form():
    # b is a vector argument. The supplied point b must remain free.
    original = form(sample(u, a) * b[0], (b,))
    result = substitute_values(original, {a: b})
    (fresh,) = result.arguments
    assert fresh != b
    assert result.expression is sample(u, b) * fresh[0]
    assert occurs_in_values(b, result) and not occurs_in_values(fresh, result)


def test_tensor_field_preserves_value_axes_and_direction_family():
    f = function(space("matrix", plane, (2, 3), "real"), "f")
    i = index("i")
    directions = tensor((h, b))
    direction = tensor((directions[i, 0], directions[i, 1]))
    d = lower(directional_derivative(sample(f, a), a, direction))
    assert d.value_shape == (2, 3)
    assert d.free_indices == ((i, 2),)


def test_factorwise_evaluation_has_zero_velocity_on_the_other_factor():
    line = euclidean_space((1,))
    f = function(space("product", (plane, line), scalar_type="real"), "f")
    assert occurs_in_values(a, sample(f, a))
    assert substitute_values(sample(f, a), {a: b}) is sample(f, b)
    velocity = tensor((h[0], h[1], Zero((), (), (), "real")))
    expected = sample(gradient(f, (plane, line)), b) @ velocity
    assert alpha_equivalent(lower(directional_derivative(sample(f, a), a, b, h)), lower(expected))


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


def test_repeated_functional_on_velocity_pressure_pairs():
    velocity = space("velocity", None, (2,), "real")
    pressure = space("pressure", None, scalar_type="real")
    X = (velocity, pressure)
    F, G, H = (function(dual_space(X), name) for name in "FGH")
    left = (function(velocity, "v"), function(pressure, "p"))
    right = (function(velocity, "w"), function(pressure, "r"))

    def vary(e):
        return directional_derivative(e, F, G, H)

    assert (F + F).argument_spaces == (X,)
    assert (F * F).argument_spaces == (X, X)
    dl, dr = apply(H, (left,)), apply(H, (right,))
    assert apply_derivatives(apply(vary(F + F), (left,))) is dl + dl
    expected = dl * apply(G, (right,)) + apply(G, (left,)) * dr
    assert apply_derivatives(apply(vary(F * F), (left, right))) is expected
    assert apply_derivatives(vary(apply(F * F, (left, right)))) is expected


def test_vary_coefficient_and_functional_before_or_after_supplying_a_fixed_test_function():
    S = space("scalar", None, scalar_type="real")
    x, y, d, v = (function(S, name) for name in "xydv")
    F, G, H = (function(dual_space(S), name) for name in "FGH")
    g, k = apply(G, (v,)), apply(H, (v,))

    def vary(e):
        return directional_derivative(e, (x, F), (y, G), (d, H))

    # x supplies no form slots, but varies in both the product and the quotient.
    expr = conditional(less_than(x, Integer(0)), x * F, F / x)
    expected = conditional(less_than(y, Integer(0)), d * g + y * k, (k - (g / y) * d) / y)
    assert apply_derivatives(apply(vary(expr), (v,))) is expected
    assert apply_derivatives(vary(apply(expr, (v,)))) is expected


def test_zero_family_exposes_indices_and_preserves_argument_spaces():
    i = index("i")
    z = Zero((), ((i, 2),), (plane,), "real")
    assert occurs_in_values(i, z)
    assert substitute_values(z, {i: 0}) is Zero((), (), (plane,), "real")
    assert not occurs_in_values(plane, z)
    assert substitute_values(z, {plane: point}) is z
