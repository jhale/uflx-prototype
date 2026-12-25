# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Callable builders and ordinary forms use the same operations."""

from functools import Placeholder

import pytest

from uflx.arithmetic import conjugate
from uflx.binding import occurs, replace
from uflx.calculus import directional_derivative
from uflx.forms import form, function, partial, value_space
from uflx.passes import expand_applications
from uflx.tensors import component_tensor, index, index_sum, tensor

from .spaces import space

V = value_space()
x, y, z, w = (function(V, c) for c in "xyzw")


def test_replacement_and_application_do_not_capture_a_free_argument_name():
    f = form(lambda u: u * w, V)
    assert f is form(x * w, x)
    assert f.argument_spaces == (V,)
    assert f.free_functions == (w,)
    assert replace(f, {y: x}) is f

    g = replace(f, {w: x})
    assert g.free_functions == (x,)
    assert g.opened.body.first is not f.opened.body.first
    assert g.opened.body is g.opened.arguments[0] * x
    assert expand_applications(partial(g, y)) is y * x
    assert expand_applications(partial(replace(g, {x: z}), y)) is y * z


@pytest.mark.parametrize("bad", [None, True, 0.0, "0", (), (x,), {0: x}])
def test_invalid_positional_values(bad):
    with pytest.raises(TypeError):
        partial(form(x, x), bad)


def test_too_many_slots():
    with pytest.raises(ValueError, match="too many"):
        partial(form(form(x + y, y), x), z, w, Placeholder)


def test_grouping_swaps_and_retained_capture():
    f = form(x * y + z, (x, y), z)
    assert partial(f) is f
    assert expand_applications(partial(f, (y, x), w)) is y * x + w
    with pytest.raises(ValueError, match="grouping"):
        expand_applications(partial(f, w))
    g = expand_applications(partial(f, (z, w)))
    assert g.free_functions == (z, w)
    assert expand_applications(partial(g, x)) is z * w + x


def test_conjugation_and_unused_family():
    C = space("complex", None, scalar_type="complex")
    a, b = function(C, "a"), function(C, "b")
    f = form(a, conjugate(a))
    assert expand_applications(partial(f, b)) is conjugate(b)
    i = index("i")
    value = tensor((x, y))[i]
    assert expand_applications(partial(form(lambda u: w, V), value)).free_indices == ((i, 2),)


def test_name_occurs_both_free_and_bound_in_a_builder():
    free = x
    f = form(lambda x: x * free, V)
    assert f.free_functions == (free,)
    assert expand_applications(partial(f, y)) is y * free
    assert f is form(lambda t: t * free, V)
    assert f is form(y * free, y)


def test_nested_builders_are_evaluated_once():
    calls = []

    def outer(a):
        calls.append(a)
        return form(lambda b: a / b, V)

    f = form(outer, V)
    assert len(calls) == 1
    assert f.argument_spaces == (V, V)
    assert f.free_functions == ()
    assert expand_applications(partial(f, x, y)) is y / x
    assert expand_applications(partial(f, z, w)) is w / z
    assert len(calls) == 1


def test_builder_arity_and_error_recovery():
    with pytest.raises(ValueError, match="one space"):
        form(lambda x, y: x * y, V)
    with pytest.raises(TypeError, match="positional"):
        form(lambda *args: args[0], V)

    def fails(u):
        raise RuntimeError("broken builder")

    with pytest.raises(RuntimeError, match="broken builder"):
        form(fails, V)
    assert form(lambda x, y: x + y, V, V) is form(x + y, x, y)


def test_builders_reject_conflicting_declarations():
    for bind in (index_sum, component_tensor):
        with pytest.raises(TypeError, match="declares its own indices"):
            bind(lambda i: x, index("i"))
    with pytest.raises(TypeError):
        directional_derivative(lambda s: s * s, x, y, at=z)
    with pytest.raises(TypeError):
        directional_derivative(lambda s: s * s, direction=y)
    with pytest.raises(TypeError):
        directional_derivative(x * x, x, z, y)


def test_index_builders_and_derivative():
    a, b = tensor((x, y)), tensor((z, w, x))
    i, j = index("i"), index("j")
    matrix = component_tensor(lambda i, j: a[i] * b[j])
    assert matrix is component_tensor(a[i] * b[j], i, j)
    nested = index_sum(lambda i: index_sum(lambda j: a[i] * b[j]))
    assert nested is index_sum(index_sum(a[i] * b[j], j), i)
    d = directional_derivative(lambda s: s * x, at=x, direction=y)
    assert d is directional_derivative(z * x, z, y, at=x)
    assert occurs(x, d)


def test_structural_replacements_still_see_composite_keys_and_spaces():
    f = form(lambda u: u * (w + y), V)
    g = replace(f, {w + y: z, w: x})
    assert expand_applications(partial(g, x)) is x * z
    plane = value_space((2,))
    g = replace(form(lambda u: u, V), {V: plane})
    assert g.argument_spaces == (plane,)
    assert expand_applications(partial(g, tensor((y, z)))) is tensor((y, z))


def test_a_previous_builders_declaration_is_free_in_the_next_builder():
    v = tensor((x, y))
    (old,) = index_sum(lambda i: v[i]).opened.indices
    summed = index_sum(lambda i: v[i] * v[old])
    assert summed.free_indices == ((old, 2),)
    assert summed.opened.indices != (old,)

    original = directional_derivative(lambda u: u * u, at=x, direction=y)
    saved = original.opened.variable
    second = directional_derivative(lambda u: u * saved, at=x, direction=y)
    assert occurs(saved, second)
    assert second.opened.variable is not saved


def test_builder_symbols_cannot_capture_user_labels():
    coefficient = function(V, ("uflx.builder", 0, 0))
    f = form(lambda u: u * coefficient, V)
    assert f.free_functions == (coefficient,)
    assert expand_applications(partial(f, x)) is x * coefficient

    old = index(("uflx.builder", 0, 0))
    v = tensor((x, y))
    summed = index_sum(lambda i: v[i] * v[old])
    assert summed.free_indices == ((old, 2),)


def test_open_argument_cannot_capture_a_reference_in_a_supplied_value():
    f = form(lambda u, v: u * v, V, V)
    other = form(lambda a, b: b - a, V, V)
    detached = other.opened.arguments[1]
    staged = expand_applications(partial(f, detached + w))
    assert occurs(detached, staged)
    assert staged.free_functions == (detached, w)
    assert expand_applications(partial(staged, y)) is (detached + w) * y


def test_both_form_styles_share_one_canonical_graph():
    f = form(x * y + w, x, y)
    assert f is form(lambda a, b: a * b + w, V, V)
    assert f is form(y * z + w, y, z)
    assert expand_applications(partial(f, z)) is form(lambda b: z * b + w, V)
    assert expand_applications(partial(f, Placeholder, z)) is form(lambda a: a * z + w, V)


def test_builders_can_close_over_an_existing_form_or_a_detached_slot():
    inner = form(lambda b: b * w, V)
    outer = form(lambda a: a * inner, V)
    assert outer.opened.body.second is inner
    assert outer is form(x * form(y * w, y), x)
    assert expand_applications(partial(outer, Placeholder, z)) is z * inner

    old = inner.opened.arguments[0]
    f = form(lambda a: a * old, V)
    assert f is form(x * old, x)
    assert f.opened.arguments[0] is not old
    assert expand_applications(partial(f, z)) is z * old


def test_outer_slot_is_visible_in_prebuilt_and_nested_forms():
    inner = form(x * y, y)
    f = form(inner, x)
    assert f is form(lambda a: form(lambda b: a * b, V), V)
    assert f is form(lambda a: form(a * y, y), V)
    assert expand_applications(partial(f, Placeholder, w)) is form(w * y, y)
    value = partial(inner, z)
    assert expand_applications(partial(f, Placeholder, value)) is form(x * z * y, y)


def test_closed_form_survives_wrapping_without_renumbering():
    f = form(lambda x: x, V)
    for _ in range(64):
        previous = f
        f = form(partial(previous, x), x)
        assert f.opened.body.form is previous
        assert f.opened.arguments[0] is not previous.opened.arguments[0]
    assert expand_applications(partial(f, z)) is z


def test_one_mixed_slot_and_two_separate_slots():
    mixed = form(x + y, (x, y))
    assert mixed is form(lambda pair: pair[0] + pair[1], (V, V))
    assert mixed.argument_spaces == ((V, V),)
    assert expand_applications(partial(mixed, (z, w))) is z + w

    separate = form(x * y, x, y)
    assert separate is form(lambda a, b: a * b, V, V)
    assert separate.argument_spaces == (V, V)
    assert expand_applications(partial(separate, z, w)) is z * w


def test_callable_preserves_product_argument_grouping():
    f = form(lambda pair, t: pair[0] * pair[1] + t, (V, V), V)
    assert f is form(x * y + z, (x, y), z)
    assert expand_applications(partial(f, (z, w))) is form(lambda t: z * w + t, V)


def test_form_view_keeps_the_body_and_grouped_arguments_together():
    from uflx.binding import open_scope
    from uflx.types import OpenForm

    f = form(x * y + w, (x, y))
    assert not hasattr(f, "expression")
    assert not hasattr(f, "arguments")
    assert not hasattr(f, "body")
    view = open_scope(f)
    assert isinstance(view, OpenForm)
    body, ((u, v),) = view
    assert body is u * v + w
    assert view.arguments != f.opened.arguments
    assert form(view.body, *view.arguments) is f
