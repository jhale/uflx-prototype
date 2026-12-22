# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Behavioral probes for the proposed binding interface, outside the public API."""

import pytest

from uflx._src.binding.alpha_hash import alpha_hash
from uflx._src.binding.occurrence import occurs_in_metadata
from uflx._src.binding.substitution import substitute
from uflx._src.nodes import Apply
from uflx.arithmetic import conjugate, num
from uflx.binding import alpha_equivalent, occurs, occurs_in_values
from uflx.calculus import directional_derivative, integral
from uflx.forms import apply, dual_space, form, function, partial, rebind
from uflx.geometry import domain_map, pull_back
from uflx.nodes import EuclideanSpace, Zero
from uflx.passes import expand_applications

from .spaces import space

V = space("binding-probe", None, scalar_type="real")
u, v, w, p = (function(V, name) for name in ("u", "v", "w", "p"))


def test_partial_is_simultaneous_and_keeps_remaining_slots():
    f = form(u * v, (u, v))
    assert partial(f, {0: v, 1: u}) is v * u
    assert alpha_equivalent(partial(f, {0: w}), form(w * v, (v,)))
    assert partial(f, {0: v, 1: u}) is partial(f, {1: u, 0: v})
    assert partial(f, {}) is f


def test_free_input_can_share_the_name_of_a_remaining_argument():
    f = form(u * v, (u, v))
    staged = partial(f, {0: v})
    assert occurs(v, staged)
    assert staged is partial(rebind(f, {v: p}), {0: v})
    assert partial(staged, {0: w}) is v * w


def test_rebind_swaps_but_rejects_capture_and_duplicates():
    f = form(u * v, (u, v))
    renamed = rebind(f, {u: v, v: u})
    assert renamed is form(v * u, (v, u))
    assert alpha_equivalent(f, renamed)
    with pytest.raises(ValueError, match="duplicate"):
        rebind(f, {u: v})
    with pytest.raises(ValueError, match="capture"):
        rebind(form(u * v, (u,)), {u: v})


def test_nested_shadowing_and_internal_capture():
    inner = form(u * v, (v,))
    assert alpha_equivalent(partial(form(inner, (v,)), {0: w}), inner)
    result = partial(form(inner, (u,)), {0: v})
    assert alpha_equivalent(result, form(v * p, (p,)))
    assert occurs(v, result)


def test_partial_requires_a_form_and_an_outer_position():
    f = form(u * v, (u, v))
    with pytest.raises(TypeError, match="explicit Form"):
        partial(f + f, {0: w})
    with pytest.raises(IndexError, match="outer argument"):
        partial(form(f, (w,)), {1: p})


def test_full_application_works_on_sums_and_nested_forms():
    f = form(u * v, (u, v))
    result = apply(f + f, (w, p))
    assert isinstance(result, Apply)
    assert expand_applications(result) is w * p + w * p
    nested = form(form(u * v, (u,)), (v,))
    assert expand_applications(apply(nested, (w, p))) is w * p
    # The supplied v remains free while the second slot receives w.
    assert expand_applications(apply(f, (v, w))) is v * w
    with pytest.raises(ValueError, match="every argument"):
        apply(f, (w,))
    assert apply(num(1), ()) is num(1)


def test_shared_and_independent_occurrences_agree_with_explicit_binders():
    # Free coefficients in one summand are bound names in the other.
    F, G = form(u * v, (u,)), form(v * u, (v,))
    a, b = function(V, "a"), function(V, "b")
    shared = form(a * v + a * u, (a,))
    independent = form((a * v) * (b * v), (a, b))
    for expr, explicit, values in ((F + G, shared, (w,)), (F * F, independent, (v, u))):
        assert expr.argument_spaces == explicit.argument_spaces
        assert expand_applications(apply(expr, values)) is expand_applications(
            apply(explicit, values)
        )


def test_curried_shared_product_preserves_grouping_and_capture():
    a, b, c = (function(V, name) for name in "abc")
    F = form(u * w + v, ((u, v),))
    G = form(u * w, (u,))
    expr = form((F + F) * G, (w,))
    explicit = form(((a * w + b) + (a * w + b)) * (c * w), ((a, b), c, w))
    assert expr.argument_spaces == explicit.argument_spaces == ((V, V), V, V)
    values = ((w, p), u, v)
    assert expand_applications(apply(expr, values)) is expand_applications(apply(explicit, values))


def test_nested_named_and_inherited_slots_with_the_same_space():
    a, b, c, d = (function(V, name) for name in "abcd")
    F = form(u * w, (u,))
    G = form(v * p, (v,))
    curried = form(F * G, (w, p))
    assert curried.argument_spaces == (V, V, V, V)
    expected = (a * c) * (b * d)
    assert expand_applications(apply(curried, (a, b, c, d))) is expected
    assert expand_applications(apply(partial(curried, {1: d}), (a, b, c))) is expected
    assert expand_applications(apply(partial(curried, {0: c}), (a, b, d))) is expected


def test_nested_grouped_entry_is_one_slot_after_inherited_arguments():
    a, b, c = (function(V, name) for name in "abc")
    curried = form(form(u * w + v, (u,)), ((w, v),))
    assert curried.argument_spaces == (V, (V, V))
    expected = a * b + c
    assert expand_applications(apply(curried, (a, (b, c)))) is expected
    assert expand_applications(apply(partial(curried, {0: (b, c)}), (a,))) is expected
    with pytest.raises(ValueError, match="grouping"):
        partial(curried, {0: b})


def test_curried_conjugated_entry_preserves_the_inherited_value():
    C = space("curried-complex", None, scalar_type="complex")
    x, y, z = (function(C, name) for name in "xyz")
    entry = conjugate(y)
    curried = form(form(x * y, (x,)), (entry,))
    # The inherited argument is also the outer bound name.
    expected = y * conjugate(z)
    assert expand_applications(apply(curried, (y, z))) is expected
    assert expand_applications(apply(partial(curried, {0: z}), (y,))) is expected


def test_shared_form_dag_is_preserved_when_binding():
    expr = form(u, (u,))
    for _ in range(32):
        expr = expr + expr
    body = expand_applications(apply(expr, (v,)))
    for _ in range(32):
        assert body.first is body.second
        body = body.first
    assert body is v


def test_mixed_entries_preserve_grouping():
    f = form(u + v, ((u, v),))
    assert partial(f, {0: (w, p)}) is w + p
    assert rebind(f, {(u, v): (w, p)}) is form(w + p, ((w, p),))
    with pytest.raises(ValueError, match="grouping"):
        partial(f, {0: w})
    with pytest.raises(ValueError, match="grouping"):
        rebind(f, {(u, v): w})


def test_conjugated_entry_and_space_validation():
    C = space("complex-binding", None, scalar_type="complex")
    c, d = function(C, "c"), function(C, "d")
    f = form(conjugate(c), (conjugate(c),))
    assert partial(f, {0: d}) is conjugate(conjugate(d))
    assert rebind(f, {conjugate(c): conjugate(d)}) is form(conjugate(d), (conjugate(d),))
    with pytest.raises(ValueError, match="conjugation"):
        rebind(f, {conjugate(c): d})
    with pytest.raises(ValueError, match="spaces"):
        rebind(form(u, (u,)), {u: c})


def test_dual_argument_is_one_slot():
    load = function(dual_space(V), "load")
    pairing = form(apply(load, (v,)), (load, v))
    symbolic_load = form(u * w, (w,))
    result = partial(pairing, {0: symbolic_load})
    assert alpha_equivalent(expand_applications(result), form(u * v, (v,)))


def test_alpha_comparison_is_lexical_and_does_not_change_identity():
    f, g = form(u, (u,)), form(v, (v,))
    assert f != g
    assert alpha_equivalent(f, g)
    assert not alpha_equivalent(form(form(u, (v,)), (u,)), form(form(u, (u,)), (v,)))
    assert not alpha_equivalent(form(u * v, (u, v)), form(u * v, (v, u)))
    assert not alpha_equivalent(form(u + v, ((u, v),)), form(u + v, (u, v)))


def test_derivative_declaration_is_bound_but_point_and_direction_are_free():
    derivative = directional_derivative(u * u, u, v, w)
    assert not occurs(u, derivative)
    assert occurs(v, derivative)
    assert occurs(w, derivative)
    assert alpha_equivalent(derivative, directional_derivative(p * p, p, v, w))
    assert substitute(derivative, {u: p}) is derivative


def geometry_data():
    P = EuclideanSpace((1,), "real")
    W = space("geometry-binding", P, value_shape=(1,), scalar_type="real")
    x, y = function(W, "x"), function(W, "y")
    return x, y, pull_back(num(1), domain_map(P, x, P))


def test_geometry_occurrence_and_capture():
    x, y, e = geometry_data()
    assert occurs(x, e)
    assert not occurs_in_metadata(x, e)
    assert occurs_in_values(x, e)
    with pytest.raises(ValueError, match="capture"):
        rebind(form(e, (y,)), {y: x})
    replacement = form(integral(e, EuclideanSpace((1,), "real")), (y,))
    dual = function(dual_space(y.space), "dual")
    # A higher-order argument can carry the retained name only in its map data.
    staged = partial(form(apply(dual, (y,)), (dual, x)), {0: replacement})
    assert occurs(x, staged)
    assert alpha_equivalent(partial(staged, {0: y}), apply(replacement, (y,)))


def test_substitution_freshens_against_capture_inside_map():
    x, _, e = geometry_data()
    original = form(u, (x,))
    result = substitute(original, {u: e})
    assert result.arguments != (x,)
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
    f = form(body, (slot,))
    assert f.argument_spaces == (((V, V), V),)
    assert f.bound() == (u, v, w)
    assert dual_space(f.argument_spaces[0]).argument_spaces == f.argument_spaces
    zero = Zero((), (), f.argument_spaces, "real")
    assert expand_applications(apply(zero, (values,))).argument_spaces == ()
    expected = x + num(2) * y + num(3) * z
    assert partial(f, {0: values}) is expand_applications(apply(f, (values,))) is expected
    renamed = rebind(f, {slot: values})
    assert renamed is form(expected, (values,))
    assert alpha_equivalent(f, renamed)
    assert alpha_hash(f) == alpha_hash(renamed)
    regrouped = form(body, ((u, (v, w)),))
    assert not alpha_equivalent(f, regrouped)
    assert alpha_hash(f) != alpha_hash(regrouped)

    with pytest.raises(ValueError, match="grouping"):
        partial(f, {0: (x, y)})
    with pytest.raises(ValueError, match="grouping"):
        rebind(f, {slot: (x, (y, z))})
    with pytest.raises(ValueError, match="grouping"):
        apply(f, ((x, y, z),))
    with pytest.raises(ValueError, match="grouping"):
        directional_derivative(body, slot, values, (x, (y, z)))
    with pytest.raises(ValueError, match="grouping"):
        directional_derivative(body, slot, (x, (y, z)), values)
    with pytest.raises(ValueError, match="distinct"):
        form(body, (((u, v), u),))
    with pytest.raises(ValueError, match="at least two"):
        form(body, (((u,), v),))
