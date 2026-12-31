# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Behavioral probes for the proposed binding interface, outside the public API."""

from functools import Placeholder

import pytest

from uflx._src.binding.occurrence import occurs_in_metadata
from uflx._src.nodes import Partial
from uflx.arithmetic import conjugate, num
from uflx.binding import free_functions, occurs, occurs_in_values, replace
from uflx.calculus import directional_derivative, integral
from uflx.forms import dual_space, form, function, partial, value_space
from uflx.geometry import domain_map, pull_back
from uflx.nodes import Zero
from uflx.passes import expand_applications

from .spaces import space

V = space("binding-probe", None, scalar_type="real")
u, v, w, p = (function(V, name) for name in ("u", "v", "w", "p"))


def test_partial_is_simultaneous_and_keeps_remaining_slots():
    f = form(u * v, u, v)
    assert expand_applications(partial(f, v, u)) is v * u
    assert expand_applications(partial(f, w)) is form(w * v, v)
    assert partial(partial(f, Placeholder, u), v) is partial(f, v, u)
    assert partial(f) is f


def test_free_input_can_share_the_name_of_a_remaining_argument():
    f = form(u * v, u, v)
    staged = expand_applications(partial(f, v))
    assert occurs(v, staged)
    assert staged is expand_applications(partial(form(u * p, u, p), v))
    assert expand_applications(partial(staged, w)) is v * w


def test_free_functions_of_an_open_expression():
    expr = partial(form(u * v, u), w) + v
    assert free_functions(expr) == (v, w)
    assert free_functions(expr) == form(expr).free_functions
    assert free_functions(form(expr, v)) == (w,)


def test_slot_order_is_independent_of_names_and_rejects_duplicates():
    f = form(u * v, u, v)
    assert f is form(v * u, v, u)
    assert f is not form(u * v, v, u)
    with pytest.raises(ValueError, match="distinct"):
        form(u * v, v, v)
    assert form(u * v, u).free_functions == (v,)


def test_nested_shadowing_and_internal_capture():
    inner = form(u * v, v)
    assert expand_applications(partial(form(inner, v), Placeholder, w)) is inner
    result = expand_applications(partial(form(inner, u), Placeholder, v))
    assert result is form(v * p, p)
    assert occurs(v, result)


def test_partial_of_a_sum_preserves_the_remaining_signature():
    f = form(u * v, u, v)
    staged = partial(f + f, w)
    assert staged.argument_spaces == (V,)
    assert partial(staged, p) is partial(f + f, w, p)
    assert expand_applications(staged) is form(w * v + w * v, v)


def test_full_application_works_on_sums_and_nested_forms():
    f = form(u * v, u, v)
    result = partial(f + f, w, p)
    assert isinstance(result, Partial)
    assert expand_applications(result) is w * p + w * p
    nested = form(form(u * v, u), v)
    assert expand_applications(partial(nested, w, p)) is w * p
    # The supplied v remains free while the second slot receives w.
    assert expand_applications(partial(f, v, w)) is v * w
    assert partial(f, w).argument_spaces == (V,)
    assert partial(num(1)) is num(1)


def test_shared_and_independent_occurrences_agree_with_explicit_binders():
    # Free coefficients in one summand are bound names in the other.
    F, G = form(u * v, u), form(v * u, v)
    a, b = function(V, "a"), function(V, "b")
    shared = form(a * v + a * u, a)
    independent = form((a * v) * (b * v), a, b)
    for expr, explicit, values in ((F + G, shared, (w,)), (F * F, independent, (v, u))):
        assert expr.argument_spaces == explicit.argument_spaces
        assert expand_applications(partial(expr, *values)) is expand_applications(
            partial(explicit, *values)
        )


def test_curried_shared_product_preserves_grouping_and_capture():
    a, b, c = (function(V, name) for name in "abc")
    F = form(u * w + v, (u, v))
    G = form(u * w, u)
    expr = form((F + F) * G, w)
    explicit = form(((a * w + b) + (a * w + b)) * (c * w), (a, b), c, w)
    assert expr.argument_spaces == explicit.argument_spaces == ((V, V), V, V)
    values = ((w, p), u, v)
    assert expand_applications(partial(expr, *values)) is expand_applications(
        partial(explicit, *values)
    )


def test_nested_named_and_inherited_slots_with_the_same_space():
    a, b, c, d = (function(V, name) for name in "abcd")
    F = form(u * w, u)
    G = form(v * p, v)
    curried = form(F * G, w, p)
    assert curried.argument_spaces == (V, V, V, V)
    expected = (a * c) * (b * d)
    assert expand_applications(partial(curried, a, b, c, d)) is expected
    assert (
        expand_applications(
            partial(
                expand_applications(partial(curried, Placeholder, Placeholder, Placeholder, d)),
                a,
                b,
                c,
            )
        )
        is expected
    )
    assert (
        expand_applications(
            partial(expand_applications(partial(curried, Placeholder, Placeholder, c)), a, b, d)
        )
        is expected
    )


def test_nested_grouped_entry_is_one_slot_after_inherited_arguments():
    a, b, c = (function(V, name) for name in "abc")
    curried = form(form(u * w + v, u), (w, v))
    assert curried.argument_spaces == (V, (V, V))
    expected = a * b + c
    assert expand_applications(partial(curried, a, (b, c))) is expected
    assert (
        expand_applications(partial(expand_applications(partial(curried, Placeholder, (b, c))), a))
        is expected
    )
    with pytest.raises(ValueError, match="grouping"):
        expand_applications(partial(curried, Placeholder, b))


def test_curried_conjugated_entry_preserves_the_inherited_value():
    C = space("curried-complex", None, scalar_type="complex")
    x, y, z = (function(C, name) for name in "xyz")
    entry = conjugate(y)
    curried = form(form(x * y, x), entry)
    # The inherited argument is also the outer bound name.
    expected = y * conjugate(z)
    assert expand_applications(partial(curried, y, z)) is expected
    assert (
        expand_applications(partial(expand_applications(partial(curried, Placeholder, z)), y))
        is expected
    )


def test_shared_form_dag_is_preserved_when_binding():
    expr = form(u, u)
    for _ in range(32):
        expr = expr + expr
    body = expand_applications(partial(expr, v))
    for _ in range(32):
        assert body.first is body.second
        body = body.first
    assert body is v


def test_mixed_entries_preserve_grouping():
    f = form(u + v, (u, v))
    assert expand_applications(partial(f, (w, p))) is w + p
    assert f is form(w + p, (w, p))
    with pytest.raises(ValueError, match="grouping"):
        expand_applications(partial(f, w))


def test_conjugated_entry_and_space_validation():
    C = space("complex-binding", None, scalar_type="complex")
    c, d = function(C, "c"), function(C, "d")
    f = form(conjugate(c), conjugate(c))
    assert expand_applications(partial(f, d)) is conjugate(conjugate(d))
    assert f is form(conjugate(d), conjugate(d))
    assert f is not form(conjugate(d), d)
    assert form(u, u) is not form(c, c)


def test_dual_argument_is_one_slot():
    load = function(dual_space(V), "load")
    pairing = form(partial(load, v), load, v)
    symbolic_load = form(u * w, w)
    result = expand_applications(partial(pairing, symbolic_load))
    assert expand_applications(result) is form(u * v, v)


def test_alpha_equivalent_forms_share_identity():
    f, g = form(u, u), form(v, v)
    assert f is g
    assert form(form(u, v), u) is not form(form(u, u), v)
    assert form(u * v, u, v) is not form(u * v, v, u)
    assert form(u + v, (u, v)) is not form(u + v, u, v)


def test_derivative_declaration_is_bound_but_point_and_direction_are_free():
    derivative = directional_derivative(u * u, u, w, at=v)
    assert not occurs(u, derivative)
    assert occurs(v, derivative)
    assert occurs(w, derivative)
    assert derivative is directional_derivative(p * p, p, w, at=v)
    assert replace(derivative, {u: p}) is derivative


def geometry_data():
    P = value_space((1,))
    W = space("geometry-binding", P, value_shape=(1,), scalar_type="real")
    x, y = function(W, "x"), function(W, "y")
    return x, y, pull_back(num(1), domain_map(P, x, P))


def test_geometry_occurrence_and_capture():
    x, y, e = geometry_data()
    assert occurs(x, e)
    assert not occurs_in_metadata(x, e)
    assert occurs_in_values(x, e)
    assert occurs(x, form(e, y))
    assert not occurs(x, form(e, x))
    replacement = form(integral(e, value_space((1,))), y)
    dual = function(dual_space(y.space), "dual")
    # A higher-order argument can carry the retained name only in its map data.
    staged = expand_applications(partial(form(partial(dual, y), dual, x), replacement))
    assert occurs(x, staged)
    assert expand_applications(partial(staged, y)) is expand_applications(partial(replacement, y))


def test_substitution_freshens_against_capture_inside_map():
    x, _, e = geometry_data()
    original = form(u, x)
    result = replace(original, {u: e})
    assert result.opened.arguments != (x,)
    assert occurs(x, result)


def test_identity_labels_do_not_create_free_occurrences():
    labelled = function(V, ("derived", u))
    assert not occurs(u, labelled)
    assert not occurs_in_metadata(u, labelled)


def test_nested_product_is_one_complete_slot():
    x, y, z = (function(V, label) for label in ("x", "y", "z"))
    slot = ((u, v), w)
    values = ((x, y), z)
    body = u + num(2) * v + num(3) * w
    f = form(body, slot)
    assert f.argument_spaces == (((V, V), V),)
    ((a, b), c) = f.opened.arguments[0]
    assert f.bound() == (a, b, c)
    assert dual_space(f.argument_spaces[0]).argument_spaces == f.argument_spaces
    zero = Zero((), (), f.argument_spaces, "real")
    assert expand_applications(partial(zero, values)).argument_spaces == ()
    expected = x + num(2) * y + num(3) * z
    assert expand_applications(partial(f, values)) is expected
    renamed = form(expected, values)
    assert f is renamed
    assert f.digest == renamed.digest
    regrouped = form(body, (u, (v, w)))
    assert f is not regrouped
    assert f.digest != regrouped.digest

    with pytest.raises(ValueError, match="grouping"):
        expand_applications(partial(f, (x, y)))
    with pytest.raises(ValueError, match="grouping"):
        expand_applications(partial(f, (x, (y, z))))
    with pytest.raises(ValueError, match="grouping"):
        partial(f, (x, y, z))
    with pytest.raises(ValueError, match="grouping"):
        directional_derivative(body, slot, (x, (y, z)), at=values)
    with pytest.raises(ValueError, match="grouping"):
        directional_derivative(body, slot, values, at=(x, (y, z)))
    with pytest.raises(ValueError, match="distinct"):
        form(body, ((u, v), u))
    with pytest.raises(ValueError, match="at least two"):
        form(body, ((u,), v))


def test_symbolic_partial_composes_without_expanding_slots():
    f = form(u * v + w, u, v, w)
    assert partial(f, Placeholder, Placeholder) is f
    staged = partial(f, Placeholder, u)
    assert partial(f, Placeholder, u, Placeholder) is staged
    assert staged.form is f
    assert staged.argument_spaces == (V, V)
    last = partial(staged, Placeholder, v)
    assert last is partial(f, Placeholder, u, v)
    assert partial(last, w) is partial(f, w, u, v)
    assert expand_applications(partial(last, w)) is w * u + v
    with pytest.raises(ValueError, match="too many"):
        partial(last, w, u)


def test_partial_preserves_mixed_slots_and_nested_order():
    f = form(form(u * w + v, u), (w, v))
    inner = partial(f, p)
    assert inner.argument_spaces == ((V, V),)
    assert partial(inner, (u, w)) is partial(partial(f, Placeholder, (u, w)), p)
    assert expand_applications(inner) is form(p * w + v, (w, v))
    with pytest.raises(TypeError):
        partial(inner, (Placeholder, w))


def test_expansion_between_calls_preserves_all_nested_argument_orders():
    from itertools import permutations

    f = form(form(u * w + v * p, w, p), u, v)
    values = (v, u, p, w)
    expected = partial(f, *values)
    for order in permutations(range(len(values))):
        remaining = list(range(len(values)))
        symbolic = expanded = f
        for position in order:
            supplied = (Placeholder,) * remaining.index(position) + (values[position],)
            remaining.remove(position)
            symbolic = partial(symbolic, *supplied)
            expanded = expand_applications(partial(expanded, *supplied))
            assert symbolic.argument_spaces == expanded.argument_spaces
        assert symbolic is expected
        assert expanded is expand_applications(expected)
