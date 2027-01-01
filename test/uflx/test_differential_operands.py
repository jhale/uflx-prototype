"""Occurrence, substitution and differentiation agree on evaluation operands."""

import pytest

from uflx._src.binding.occurrence import occurs_in_metadata
from uflx._src.nodes.structure import nodes_in, value_operands
from uflx.arithmetic import conditional, less_than
from uflx.binding import occurs, occurs_in_values, value_substitution
from uflx.calculus import coordinate, directional_derivative, evaluate_at, gradient
from uflx.domains import domain
from uflx.forms import apply, compose, operator, variable
from uflx.nodes import Integer, Zero
from uflx.optimisation import lower_optimised
from uflx.passes import apply_derivatives, expand_applications, lower
from uflx.spaces import dual_space, euclidean_space, function_space
from uflx.tensors import index, index_sum, tensor

from .spaces import space

point = euclidean_space(0)
plane = euclidean_space(2)
a, b, h = (variable(name, euclidean_space(2)) for name in "abh")
V = space("field", plane, scalar_type="real")
u, q = (variable(name, V) for name in "uq")


def test_operand_walk_includes_the_position_but_preserves_types_and_labels():
    e = apply(u, a)
    assert nodes_in(e, e.operand_fields) == (u, e.point)
    assert e.point is a
    assert value_operands(e) == (u, a)
    assert value_operands(e.point) == ()
    assert occurs(a, e) and occurs_in_values(a, e)
    assert not occurs_in_metadata(a, e)
    assert occurs_in_values(a, e.point)
    assert value_substitution({a: b})(e.point) is apply(u, b).point
    assert occurs_in_metadata(plane, e) and not occurs_in_values(plane, e)
    assert value_substitution({a: b})(e) is apply(u, b)
    assert value_substitution({plane: point})(e) is e
    labelled = variable(("field", a), V)
    assert not occurs_in_values(a, apply(labelled, b))
    assert value_substitution({a: b})(apply(labelled, a)) is apply(labelled, b)


def test_one_substitution_updates_field_and_position_simultaneously():
    e = apply(u, a)
    assert value_substitution({u: q, a: b, b: h})(e) is apply(q, b)
    assert value_substitution({e: apply(u, h), a: b})(e) is apply(u, h)


def test_bound_position_is_protected_but_the_derivative_point_is_free():
    e = apply(u, a)
    bound = operator(e, a)
    assert not occurs_in_values(a, bound)
    assert value_substitution({a: b})(bound) is bound
    d = directional_derivative(e, a, h, at=a)
    assert value_substitution({a: b})(d) is directional_derivative(e, a, h, at=b)


def test_index_selection_reaches_a_position_and_preserves_its_binder():
    i = index("i")
    positions = tensor((a, b))
    location = tensor((positions[i, 0], positions[i, 1]))
    e = apply(u, location)
    assert occurs_in_values(i, e)
    assert value_substitution({i: 0})(e) is apply(u, value_substitution({i: 0})(location))

    bound = index_sum(e, i)
    assert not occurs_in_values(i, bound)
    assert value_substitution({i: 0})(bound) is bound


def test_position_is_an_operand_even_when_the_field_is_spatially_constant():
    e = value_substitution({u: Integer(1)})(apply(u, a))
    assert occurs_in_values(a, e)
    assert value_substitution({a: b})(e) is value_substitution({u: Integer(1)})(apply(u, b))
    assert lower(directional_derivative(e, a, h, at=b)) is Zero((), (), (), "real")
    assert (
        lower(directional_derivative(value_substitution({u: a[0]})(apply(u, a)), a, h, at=b))
        is h[0]
    )


def test_coordinate_sample_and_composition_reduce_before_differentiating():
    x = coordinate(plane)
    assert apply_derivatives(directional_derivative(apply(x[0], a), a, h, at=b)) is h[0]
    translated = compose(u, x + a)
    # Both the inner translation and the outer position vary.
    e = apply(translated, a)
    expected = apply(gradient(u, plane), b + b) @ (h + h)
    assert lower(directional_derivative(e, a, h, at=b)) is lower(expected)


@pytest.mark.parametrize("shape", [(), (2,), (2, 3), (2, 1, 2)])
def test_moving_point_contracts_only_coordinate_axes(shape):
    domain = euclidean_space(*shape)
    x, y, direction = (variable(name, domain) for name in ("x", "y", "direction"))
    field = variable("field", space("vector", domain, (4,), "real"))
    sample = apply(field, x)
    result = lower(directional_derivative(sample, x, direction, at=y))

    G = apply(gradient(field, domain), y)
    axes = tuple(index(name) for name in "ijk"[: len(shape)])
    expected = index_sum(G[(..., *axes)] * direction[axes], *axes)
    assert result.value_shape == (4,)
    assert result is lower(expected)


def test_simultaneous_variation_at_an_explicit_point():
    e = apply(u, a)
    v = variable("v", V)
    d = directional_derivative(e, (u, a), (q, h), at=(v, b))
    expected = apply(q, b) + apply(gradient(v, plane), b) @ h
    assert lower(d) is lower(expected)
    assert lower(directional_derivative(e, u, q)) is apply(q, a)


def test_vary_an_indexed_observation_before_or_after_binding_the_field():
    W = space("vector", plane, (2,), "real")
    w, v = (variable(name, W) for name in "wv")
    i, j = index("i"), index("j")
    observation = operator(apply(w[i], a), w)
    variation = directional_derivative(observation, a, h, at=b)

    assert nodes_in(w[i], w[i].operand_fields) == (w, i)
    assert value_operands(w[i]) == (w,)
    assert variation.argument_spaces == (W,)
    assert variation.free_indices == ((i, 2),)
    G = apply(gradient(v, plane), b)
    expected = lower(index_sum(G[..., j] * h[j], j)[i])
    assert lower(apply(variation, v)) is expected
    applied = apply(observation, v)
    assert lower(directional_derivative(applied, a, h, at=b)) is expected


def test_position_substitution_avoids_capture_in_an_enclosing_form():
    # b is a vector argument. The supplied point b must remain free.
    original = operator(apply(u, a) * b[0], b)
    result = value_substitution({a: b})(original)
    (fresh,) = result.opened.arguments
    assert fresh != b
    assert result.opened.body is apply(u, b) * fresh[0]
    assert occurs_in_values(b, result) and not occurs_in_values(fresh, result)


def test_tensor_field_preserves_value_axes_and_direction_family():
    f = variable("f", space("matrix", plane, (2, 3), "real"))
    i = index("i")
    directions = tensor((h, b))
    direction = tensor((directions[i, 0], directions[i, 1]))
    d = lower(directional_derivative(apply(f, a), a, direction))
    assert d.value_shape == (2, 3)
    assert d.free_indices == ((i, 2),)


def test_factorwise_evaluation_has_zero_velocity_on_the_other_factor():
    line = euclidean_space(1)
    f = variable("f", space("product", (plane, line), scalar_type="real"))

    def section(g, p):
        return compose(g, tensor((p[0], p[1], coordinate(line)[0])))

    assert occurs_in_values(a, section(f, a))
    assert value_substitution({a: b})(section(f, a)) is section(f, b)
    velocity = tensor((h[0], h[1], Zero((), (), (), "real")))
    expected = section(gradient(f, (plane, line)), b) @ velocity
    assert lower(directional_derivative(section(f, a), a, h, at=b)) is lower(expected)


def test_moving_predicate_is_evaluated_at_the_point_without_a_tangent():
    def select(position, first, second):
        return conditional(less_than(apply(u, position), Integer(0)), first, second)

    e = select(a, apply(u, a), apply(q, a))
    expected = select(b, apply(gradient(u, plane), b) @ h, apply(gradient(q, plane), b) @ h)
    assert lower(directional_derivative(e, a, h, at=b)) is lower(expected)


def test_application_supplies_only_the_branches_and_numerator():
    predicate = less_than(apply(u, a), Integer(0))
    f = operator(apply(u, a), u)
    g = conditional(predicate, f, f / Integer(2))
    value = apply(q, a)
    assert expand_applications(apply(g, q)) is conditional(predicate, value, value / Integer(2))


def test_repeated_functional_on_velocity_pressure_pairs():
    velocity = space("velocity", None, (2,), "real")
    pressure = space("pressure", None, scalar_type="real")
    X = (velocity, pressure)
    F, G, H = (variable(name, dual_space(X)) for name in "FGH")
    left = (variable("v", velocity), variable("p", pressure))
    right = (variable("w", velocity), variable("r", pressure))

    def vary(e):
        return directional_derivative(e, F, H, at=G)

    assert (F + F).argument_spaces == (X,)
    assert (F * F).argument_spaces == (X, X)
    dl, dr = apply(H, left), apply(H, right)
    assert apply_derivatives(apply(vary(F + F), left)) is dl + dl
    expected = dl * apply(G, right) + apply(G, left) * dr
    assert apply_derivatives(apply(vary(F * F), left, right)) is expected
    assert apply_derivatives(vary(apply(F * F, left, right))) is expected


def test_vary_coefficient_and_functional_before_or_after_supplying_a_fixed_test_function():
    S = space("scalar", None, scalar_type="real")
    x, y, d, v = (variable(name, S) for name in "xydv")
    F, G, H = (variable(name, dual_space(S)) for name in "FGH")
    g, k = apply(G, v), apply(H, v)

    def vary(e):
        return directional_derivative(e, (x, F), (d, H), at=(y, G))

    # x supplies no form slots, but varies in both the product and the quotient.
    expr = conditional(less_than(x, Integer(0)), x * F, F / x)
    expected = conditional(less_than(y, Integer(0)), d * g + y * k, (k - (g / y) * d) / y)
    assert apply_derivatives(apply(vary(expr), v)) is expected
    assert apply_derivatives(vary(apply(expr, v))) is expected


def test_zero_family_exposes_indices_and_preserves_argument_spaces():
    i = index("i")
    vectors = euclidean_space(2)
    z = Zero((), ((i, 2),), (vectors,), "real")
    assert occurs_in_values(i, z)
    assert value_substitution({i: 0})(z) is Zero((), (), (vectors,), "real")
    assert not occurs_in_values(vectors, z)
    assert value_substitution({vectors: euclidean_space(0)})(z) is z


def test_product_checks_dependence_before_evaluating_equal_factors():
    x, y, d = (variable(name, euclidean_space()) for name in "xyd")

    def vary(e):
        return apply_derivatives(directional_derivative(e, x, d, at=y))

    assert vary(x * y) is d * y
    assert vary(y * x) is y * d
    assert vary(x * x) is d * y + y * d


def test_product_keeps_fixed_form_slot_and_direction_indices():
    s = space("scalar-slot", None, scalar_type="real")
    f = variable("functional", dual_space(s))
    x, y = (variable(name, s) for name in "xy")
    i = index("direction")
    direction = tensor((x, y))[i]
    result = apply_derivatives(directional_derivative(x * f, x, direction))

    assert result is direction * f
    assert result.argument_spaces == (s,)
    assert result.free_indices == ((i, 2),)


def test_evaluation_binds_field_and_point_independently():
    D = domain("Ω", 2, euclidean_space(2))
    V = function_space("V", D, euclidean_space())
    w, v = variable("w", V), variable("v", V)
    evaluate = operator(evaluate_at(w, a), w, a)
    value = apply(apply(evaluate, v), b)
    assert value.domain is None
    assert expand_applications(value) is evaluate_at(v, b)
    assert lower_optimised(evaluate_at(coordinate(D), b)) is b

    delta = operator(evaluate_at(w, b), w)
    assert expand_applications(apply(delta, v)) is evaluate_at(v, b)
    assert lower(directional_derivative(value, v, w)) is lower(evaluate_at(w, b))
    assert lower(directional_derivative(value, b, h)) is lower(evaluate_at(gradient(v) @ h, b))


def test_point_on_embedded_domain_uses_ambient_coordinates():
    D = domain("Γ", 1, euclidean_space(2))
    w = variable("w", function_space("W", D, euclidean_space(3)))
    points = variable("points", euclidean_space(4, 2))
    i = index("i")
    value = evaluate_at(w, points[i])
    assert value.free_indices == ((i, 4),)
    assert value.value_shape == (3,)
    assert value.domain is None

    with pytest.raises(ValueError, match="invalid coordinate expression"):
        evaluate_at(w, variable("s", euclidean_space(1)))


def test_composed_maps_associate_before_and_after_differentiation():
    x = coordinate(plane)
    translate = x + a
    shift = x + b
    left = apply(compose(translate, shift), h)
    right = apply(translate, apply(shift, h))

    assert left.domain is right.domain is None
    assert lower(left) is lower(right)
    assert lower(apply(u, left)) is lower(apply(u, right)) is lower(apply(u, h + b + a))

    dl = directional_derivative(apply(u, left), h, a)
    dr = directional_derivative(apply(u, right), h, a)
    assert lower(dl) is lower(dr)
    expected = apply(gradient(u, plane), h + b + a) @ a
    assert lower_optimised(dl) is lower_optimised(expected)


def test_constant_map_with_explicit_argument():
    line = euclidean_space(1)
    t = variable("t", line)
    constant = operator(b, t)
    projection = tensor((coordinate(plane)[0],))
    assert lower(apply(compose(constant, projection), a)) is b

    with pytest.raises(ValueError):
        compose(constant, coordinate(plane))


def test_composition_through_a_product_preserves_repeated_factor_order():
    product = (plane, plane)
    x, y = coordinate(plane), coordinate(product)
    duplicate = tensor((x[0], x[1], x[1], x[0]))
    second = tensor((y[2], y[3]))
    flip = compose(second, duplicate)

    assert lower_optimised(flip) is tensor((x[1], x[0]))
    assert lower(compose(u, flip)) is lower(compose(compose(u, second), duplicate))


def test_factorwise_evaluations_keep_the_untouched_domains():
    line = euclidean_space(1)
    f = variable("f", space("product", (plane, line), scalar_type="real"))
    t = variable("t", line)
    first = compose(f, tensor((a[0], a[1], coordinate(line)[0])))
    second = apply(first, t)

    assert first.domain == line
    assert second.domain is None
    assert lower(second) is lower(apply(f, tensor((a[0], a[1], t[0]))))
