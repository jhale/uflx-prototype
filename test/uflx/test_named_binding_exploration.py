# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Behavioral probes for the proposed binding interface, outside the public API."""

from functools import Placeholder

import pytest

from uflx._src.binding.occurrence import occurs_in_metadata
from uflx._src.nodes import Application
from uflx.arithmetic import conjugate, num
from uflx.binding import free_variables, occurs, replace
from uflx.calculus import coordinate, directional_derivative, integral
from uflx.forms import apply, operator, variable
from uflx.nodes import Zero
from uflx.passes import expand_applications
from uflx.spaces import dual_space, euclidean_space

from .spaces import space

V = space("binding-probe", None, scalar_type="real")
u, v, w, p = (variable(name, V) for name in ("u", "v", "w", "p"))


def test_partial_is_simultaneous_and_keeps_remaining_slots():
    f = operator(u * v, u, v)
    assert expand_applications(apply(f, v, u)) is v * u
    assert expand_applications(apply(f, w)) is operator(w * v, v)
    assert apply(apply(f, Placeholder, u), v) is apply(f, v, u)
    assert apply(f) is f


def test_free_input_can_share_the_name_of_a_remaining_argument():
    f = operator(u * v, u, v)
    staged = expand_applications(apply(f, v))
    assert occurs(v, staged)
    assert staged is expand_applications(apply(operator(u * p, u, p), v))
    assert expand_applications(apply(staged, w)) is v * w


def test_free_functions_of_an_open_expression():
    expr = apply(operator(u * v, u), w) + v
    assert free_variables(expr) == (v, w)
    assert free_variables(expr) == operator(expr).free_variables
    assert free_variables(operator(expr, v)) == (w,)


def test_free_variables_distinguish_bound_and_free_uses_of_the_same_name():
    inner = operator(u * v, u)
    expr = apply(inner, w) + u
    assert free_variables(expr) == (v, w, u)
    assert free_variables(operator(expr, v, w)) == (u,)


def test_slot_order_is_independent_of_names_and_rejects_duplicates():
    f = operator(u * v, u, v)
    assert f is operator(v * u, v, u)
    assert f is not operator(u * v, v, u)
    with pytest.raises(ValueError, match="distinct"):
        operator(u * v, v, v)
    assert operator(u * v, u).free_variables == (v,)


def test_nested_shadowing_and_internal_capture():
    inner = operator(u * v, v)
    assert expand_applications(apply(operator(inner, v), Placeholder, w)) is inner
    result = expand_applications(apply(operator(inner, u), Placeholder, v))
    assert result is operator(v * p, p)
    assert occurs(v, result)


def test_partial_of_a_sum_preserves_the_remaining_signature():
    f = operator(u * v, u, v)
    staged = apply(f + f, w)
    assert staged.argument_spaces == (V,)
    assert apply(staged, p) is apply(f + f, w, p)
    assert expand_applications(staged) is operator(w * v + w * v, v)


def test_full_application_works_on_sums_and_nested_forms():
    f = operator(u * v, u, v)
    result = apply(f + f, w, p)
    assert isinstance(result, Application)
    assert expand_applications(result) is w * p + w * p
    nested = operator(operator(u * v, u), v)
    assert expand_applications(apply(nested, w, p)) is w * p
    # The supplied v remains free while the second slot receives w.
    assert expand_applications(apply(f, v, w)) is v * w
    assert apply(f, w).argument_spaces == (V,)
    assert apply(num(1)) is num(1)


def test_shared_and_independent_occurrences_agree_with_explicit_binders():
    # Free coefficients in one summand are bound names in the other.
    F, G = operator(u * v, u), operator(v * u, v)
    a, b = variable("a", V), variable("b", V)
    shared = operator(a * v + a * u, a)
    independent = operator((a * v) * (b * v), a, b)
    for expr, explicit, values in ((F + G, shared, (w,)), (F * F, independent, (v, u))):
        assert expr.argument_spaces == explicit.argument_spaces
        assert expand_applications(apply(expr, *values)) is expand_applications(
            apply(explicit, *values)
        )


def test_curried_shared_product_preserves_grouping_and_capture():
    a, b, c = (variable(name, V) for name in "abc")
    F = operator(u * w + v, (u, v))
    G = operator(u * w, u)
    expr = operator((F + F) * G, w)
    explicit = operator(((a * w + b) + (a * w + b)) * (c * w), (a, b), c, w)
    assert expr.argument_spaces == explicit.argument_spaces == ((V, V), V, V)
    values = ((w, p), u, v)
    assert expand_applications(apply(expr, *values)) is expand_applications(
        apply(explicit, *values)
    )


def test_nested_named_and_inherited_slots_with_the_same_space():
    a, b, c, d = (variable(name, V) for name in "abcd")
    F = operator(u * w, u)
    G = operator(v * p, v)
    curried = operator(F * G, w, p)
    assert curried.argument_spaces == (V, V, V, V)
    expected = (a * c) * (b * d)
    assert expand_applications(apply(curried, a, b, c, d)) is expected
    assert (
        expand_applications(
            apply(
                expand_applications(apply(curried, Placeholder, Placeholder, Placeholder, d)),
                a,
                b,
                c,
            )
        )
        is expected
    )
    assert (
        expand_applications(
            apply(expand_applications(apply(curried, Placeholder, Placeholder, c)), a, b, d)
        )
        is expected
    )


def test_nested_grouped_entry_is_one_slot_after_inherited_arguments():
    a, b, c = (variable(name, V) for name in "abc")
    curried = operator(operator(u * w + v, u), (w, v))
    assert curried.argument_spaces == (V, (V, V))
    expected = a * b + c
    assert expand_applications(apply(curried, a, (b, c))) is expected
    assert (
        expand_applications(apply(expand_applications(apply(curried, Placeholder, (b, c))), a))
        is expected
    )
    with pytest.raises(ValueError, match="grouping"):
        expand_applications(apply(curried, Placeholder, b))


def test_curried_conjugated_entry_preserves_the_inherited_value():
    C = space("curried-complex", None, scalar_type="complex")
    x, y, z = (variable(name, C) for name in "xyz")
    entry = conjugate(y)
    curried = operator(operator(x * y, x), entry)
    # The inherited argument is also the outer bound name.
    expected = y * conjugate(z)
    assert expand_applications(apply(curried, y, z)) is expected
    assert (
        expand_applications(apply(expand_applications(apply(curried, Placeholder, z)), y))
        is expected
    )


def test_shared_form_dag_is_preserved_when_binding():
    expr = operator(u, u)
    for _ in range(32):
        expr = expr + expr
    body = expand_applications(apply(expr, v))
    for _ in range(32):
        assert body.first is body.second
        body = body.first
    assert body is v


def test_mixed_entries_preserve_grouping():
    f = operator(u + v, (u, v))
    assert expand_applications(apply(f, (w, p))) is w + p
    assert f is operator(w + p, (w, p))
    with pytest.raises(ValueError, match="grouping"):
        expand_applications(apply(f, w))


def test_conjugated_entry_and_space_validation():
    C = space("complex-binding", None, scalar_type="complex")
    c, d = variable("c", C), variable("d", C)
    f = operator(conjugate(c), conjugate(c))
    assert expand_applications(apply(f, d)) is conjugate(conjugate(d))
    assert f is operator(conjugate(d), conjugate(d))
    assert f is not operator(conjugate(d), d)
    assert operator(u, u) is not operator(c, c)


def test_dual_argument_is_one_slot():
    load = variable("load", dual_space(V))
    pairing = operator(apply(load, v), load, v)
    symbolic_load = operator(u * w, w)
    result = expand_applications(apply(pairing, symbolic_load))
    assert expand_applications(result) is operator(u * v, v)


def test_alpha_equivalent_forms_share_identity():
    f, g = operator(u, u), operator(v, v)
    assert f is g
    assert operator(operator(u, v), u) is not operator(operator(u, u), v)
    assert operator(u * v, u, v) is not operator(u * v, v, u)
    assert operator(u + v, (u, v)) is not operator(u + v, u, v)


def test_derivative_declaration_is_bound_but_point_and_direction_are_free():
    derivative = directional_derivative(u * u, u, w, at=v)
    assert not occurs(u, derivative)
    assert occurs(v, derivative)
    assert occurs(w, derivative)
    assert derivative is directional_derivative(p * p, p, w, at=v)
    assert replace(derivative, {u: p}) is derivative


def geometry_data():
    P = euclidean_space(1)
    W = space("geometry-binding", P, value_shape=(1,), scalar_type="real")
    x, y = variable("x", W), variable("y", W)
    return x, y, apply(coordinate(P)[0], x)


def test_geometry_occurrence_and_capture():
    x, y, e = geometry_data()
    assert occurs(x, e)
    assert not occurs_in_metadata(x, e)
    assert x in free_variables(e)
    assert occurs(x, operator(e, y))
    assert not occurs(x, operator(e, x))
    replacement = operator(integral(e * y[0], euclidean_space(1)), y)
    dual = variable("dual", dual_space(y.space))
    # A higher-order argument can carry the retained name only in its map data.
    staged = expand_applications(apply(operator(apply(dual, y), dual, x), replacement))
    assert occurs(x, staged)
    assert expand_applications(apply(staged, y)) is expand_applications(apply(replacement, y))


def test_substitution_freshens_against_capture_inside_map():
    x, _, e = geometry_data()
    original = operator(u, x)
    result = replace(original, {u: e})
    assert result.opened.arguments != (x,)
    assert occurs(x, result)


def test_identity_labels_do_not_create_free_occurrences():
    labelled = variable(("derived", u), V)
    assert not occurs(u, labelled)
    assert not occurs_in_metadata(u, labelled)


def test_nested_product_is_one_complete_slot():
    x, y, z = (variable(label, V) for label in ("x", "y", "z"))
    slot = ((u, v), w)
    values = ((x, y), z)
    body = u + num(2) * v + num(3) * w
    f = operator(body, slot)
    assert f.argument_spaces == (((V, V), V),)
    ((a, b), c) = f.opened.arguments[0]
    assert f.bound() == (a, b, c)
    assert dual_space(f.argument_spaces[0]).argument_spaces == f.argument_spaces
    zero = Zero((), (), f.argument_spaces, "real")
    assert expand_applications(apply(zero, values)).argument_spaces == ()
    expected = x + num(2) * y + num(3) * z
    assert expand_applications(apply(f, values)) is expected
    renamed = operator(expected, values)
    assert f is renamed
    assert f.digest == renamed.digest
    regrouped = operator(body, (u, (v, w)))
    assert f is not regrouped
    assert f.digest != regrouped.digest

    with pytest.raises(ValueError, match="grouping"):
        expand_applications(apply(f, (x, y)))
    with pytest.raises(ValueError, match="grouping"):
        expand_applications(apply(f, (x, (y, z))))
    with pytest.raises(ValueError, match="grouping"):
        apply(f, (x, y, z))
    with pytest.raises(ValueError, match="grouping"):
        directional_derivative(body, slot, (x, (y, z)), at=values)
    with pytest.raises(ValueError, match="grouping"):
        directional_derivative(body, slot, values, at=(x, (y, z)))
    with pytest.raises(ValueError, match="distinct"):
        operator(body, ((u, v), u))
    with pytest.raises(ValueError, match="at least two"):
        operator(body, ((u,), v))


def test_symbolic_partial_composes_without_expanding_slots():
    f = operator(u * v + w, u, v, w)
    assert apply(f, Placeholder, Placeholder) is f
    staged = apply(f, Placeholder, u)
    assert apply(f, Placeholder, u, Placeholder) is staged
    assert staged.operator is f
    assert staged.argument_spaces == (V, V)
    last = apply(staged, Placeholder, v)
    assert last is apply(f, Placeholder, u, v)
    assert apply(last, w) is apply(f, w, u, v)
    assert expand_applications(apply(last, w)) is w * u + v
    with pytest.raises(ValueError, match="too many"):
        apply(last, w, u)


def test_partial_preserves_mixed_slots_and_nested_order():
    f = operator(operator(u * w + v, u), (w, v))
    inner = apply(f, p)
    assert inner.argument_spaces == ((V, V),)
    assert apply(inner, (u, w)) is apply(apply(f, Placeholder, (u, w)), p)
    assert expand_applications(inner) is operator(p * w + v, (w, v))
    with pytest.raises(TypeError):
        apply(inner, (Placeholder, w))


def test_expansion_between_calls_preserves_all_nested_argument_orders():
    from itertools import permutations

    f = operator(operator(u * w + v * p, w, p), u, v)
    values = (v, u, p, w)
    expected = apply(f, *values)
    for order in permutations(range(len(values))):
        remaining = list(range(len(values)))
        symbolic = expanded = f
        for position in order:
            supplied = (Placeholder,) * remaining.index(position) + (values[position],)
            remaining.remove(position)
            symbolic = apply(symbolic, *supplied)
            expanded = expand_applications(apply(expanded, *supplied))
            assert symbolic.argument_spaces == expanded.argument_spaces
        assert symbolic is expected
        assert expanded is expand_applications(expected)
