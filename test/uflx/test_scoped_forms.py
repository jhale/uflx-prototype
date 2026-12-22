# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Callable builders and ordinary forms use the same operations."""

import pytest

from uflx import scoped
from uflx.arithmetic import conjugate
from uflx.binding import alpha_equivalent, occurs, replace
from uflx.calculus import directional_derivative
from uflx.forms import apply, form, function, partial
from uflx.geometry import euclidean_space
from uflx.passes import expand_applications
from uflx.tensors import component_tensor, index, index_sum, tensor

from .spaces import space

V = euclidean_space()
x, y, z, w = (function(V, c) for c in "xyzw")


def test_replacement_and_application_do_not_capture_a_free_argument_name():
    f = scoped.form(V, lambda u: u * w)
    assert f is form(x * w, (x,)).canonical
    assert f.argument_spaces == (V,)
    assert f.free_functions == (w,)
    assert replace(f, {y: x}) is f

    g = replace(f, {w: x})
    assert g.free_functions == (x,)
    assert g.opened.body.first is not f.opened.body.first
    assert g.opened.body is g.opened.arguments[0] * x
    assert partial(g, {0: y}) is y * x
    assert expand_applications(apply(g, (y,))) is y * x
    assert partial(replace(g, {x: z}), {0: y}) is y * z


@pytest.mark.parametrize("position", [x, True, 0.0, "0"])
def test_positions_must_be_integers(position):
    with pytest.raises(TypeError, match="integer"):
        partial(form(x, (x,)), {position: w})


@pytest.mark.parametrize("position", [-1, 1, 2])
def test_positions_must_address_the_current_outer_arguments(position):
    with pytest.raises(IndexError, match="outer argument"):
        partial(form(form(x + y, (y,)), (x,)), {position: z})


def test_grouping_swaps_and_retained_capture():
    f = form(x * y + z, ((x, y), z))
    assert partial(f, {}) is f
    assert partial(f, {0: (y, x), 1: w}) is y * x + w
    with pytest.raises(ValueError, match="grouping"):
        partial(f, {0: w})
    g = partial(f, {0: (z, w)})
    assert g.free_functions == (z, w)
    assert partial(g, {0: x}) is z * w + x


def test_conjugation_and_unused_family():
    C = space("complex", None, scalar_type="complex")
    a, b = function(C, "a"), function(C, "b")
    f = form(a, (conjugate(a),))
    assert partial(f, {0: b}) is conjugate(b)
    i = index("i")
    value = tensor((x, y))[i]
    assert partial(scoped.form(V, lambda u: w), {0: value}).free_indices == ((i, 2),)


def test_name_occurs_both_free_and_bound_in_a_builder():
    free = x
    f = scoped.form(V, lambda x: x * free)
    assert f.free_functions == (free,)
    assert partial(f, {0: y}) is y * free
    assert f is scoped.form(V, lambda t: t * free)
    assert f is form(y * free, (y,)).canonical


def test_nested_builders_are_evaluated_once():
    calls = []

    def outer(a):
        calls.append(a)
        return scoped.form(V, lambda b: a / b)

    f = scoped.form(V, outer)
    assert len(calls) == 1
    assert f.argument_spaces == (V, V)
    assert f.free_functions == ()
    assert expand_applications(apply(f, (x, y))) is y / x
    assert expand_applications(apply(f, (z, w))) is w / z
    assert len(calls) == 1


def test_builder_arity_and_error_recovery():
    with pytest.raises(ValueError, match="one space"):
        scoped.form(V, lambda x, y: x * y)
    with pytest.raises(TypeError, match="positional"):
        scoped.form(V, lambda *args: args[0])

    def fails(u):
        raise RuntimeError("broken builder")

    with pytest.raises(RuntimeError, match="broken builder"):
        scoped.form(V, fails)
    assert scoped.form((V, V), lambda x, y: x + y) is form(x + y, (x, y)).canonical


def test_index_builders_and_derivative():
    a, b = tensor((x, y)), tensor((z, w, x))
    i, j = index("i"), index("j")
    matrix = scoped.component_tensor(lambda i, j: a[i] * b[j])
    assert alpha_equivalent(matrix, component_tensor(a[i] * b[j], (i, j)))
    nested = scoped.index_sum(lambda i: scoped.index_sum(lambda j: a[i] * b[j]))
    assert alpha_equivalent(nested, index_sum(index_sum(a[i] * b[j], (j,)), (i,)))
    d = scoped.directional_derivative(lambda s: s * x, at=x, direction=y)
    assert alpha_equivalent(d, directional_derivative(z * x, z, x, y))
    assert occurs(x, d)


def test_structural_replacements_still_see_composite_keys_and_spaces():
    f = scoped.form(V, lambda u: u * (w + y))
    g = replace(f, {w + y: z, w: x})
    assert partial(g, {0: x}) is x * z
    plane = euclidean_space((2,))
    g = replace(scoped.form(V, lambda u: u), {V: plane})
    assert g.argument_spaces == (plane,)
    assert partial(g, {0: tensor((y, z))}) is tensor((y, z))


def test_a_previous_builders_declaration_is_free_in_the_next_builder():
    v = tensor((x, y))
    (old,) = scoped.index_sum(lambda i: v[i]).opened.indices
    summed = scoped.index_sum(lambda i: v[i] * v[old])
    assert summed.free_indices == ((old, 2),)
    assert summed.opened.indices != (old,)

    original = scoped.directional_derivative(lambda u: u * u, at=x, direction=y)
    saved = original.opened.variable
    second = scoped.directional_derivative(lambda u: u * saved, at=x, direction=y)
    assert occurs(saved, second)
    assert second.opened.variable is not saved


def test_builder_symbols_cannot_capture_user_labels():
    coefficient = function(V, ("uflx.builder", 0, 0))
    f = scoped.form(V, lambda u: u * coefficient)
    assert f.free_functions == (coefficient,)
    assert partial(f, {0: x}) is x * coefficient

    old = index(("uflx.builder", 0, 0))
    v = tensor((x, y))
    summed = scoped.index_sum(lambda i: v[i] * v[old])
    assert summed.free_indices == ((old, 2),)


def test_open_argument_cannot_capture_a_reference_in_a_supplied_value():
    f = scoped.form((V, V), lambda u, v: u * v)
    other = scoped.form((V, V), lambda a, b: b - a)
    detached = other.opened.arguments[1]
    staged = partial(f, {0: detached + w})
    assert occurs(detached, staged)
    assert staged.free_functions == (detached, w)
    assert partial(staged, {0: y}) is (detached + w) * y


def test_both_form_styles_share_one_canonical_graph():
    f = form(x * y + w, (x, y))
    assert f is form((V, V), lambda a, b: a * b + w)
    assert f is form(y * z + w, (y, z)) is f.canonical
    assert partial(f, {0: z}) is form(V, lambda b: z * b + w)
    assert partial(f, {1: z}) is form(V, lambda a: a * z + w)


def test_builders_can_close_over_an_existing_form_or_a_detached_slot():
    inner = form(V, lambda b: b * w)
    outer = form(V, lambda a: a * inner)
    assert outer.opened.body.second is inner
    assert outer is form(x * form(y * w, (y,)), (x,))
    assert partial(outer, {0: z}) is z * inner

    old = inner.opened.arguments[0]
    f = form(V, lambda a: a * old)
    assert f is form(x * old, (x,))
    assert f.opened.arguments[0] is not old
    assert partial(f, {0: z}) is z * old


def test_outer_slot_is_visible_in_prebuilt_and_nested_forms():
    inner = form(x * y, (y,))
    f = form(inner, (x,))
    assert f is form(V, lambda a: form(V, lambda b: a * b))
    assert f is form(V, lambda a: form(a * y, (y,)))
    assert partial(f, {0: w}) is form(w * y, (y,))
    value = apply(inner, (z,))
    assert partial(f, {0: value}) is form(value * y, (y,))


def test_closed_form_survives_wrapping_without_renumbering():
    f = form(V, lambda x: x)
    for _ in range(64):
        previous = f
        f = form(apply(previous, (x,)), (x,))
        assert f.opened.body.form is previous
        assert f.opened.arguments[0] is not previous.opened.arguments[0]
    assert expand_applications(apply(f, (z,))) is z


def test_callable_preserves_product_argument_grouping():
    f = form(((V, V), V), lambda pair, t: pair[0] * pair[1] + t)
    assert f is form(x * y + z, ((x, y), z))
    assert partial(f, {0: (z, w)}) is form(V, lambda t: z * w + t)


def test_form_view_keeps_the_body_and_grouped_arguments_together():
    from uflx.binding import open_scope
    from uflx.types import OpenForm

    f = form(x * y + w, ((x, y),))
    assert not hasattr(f, "expression")
    assert not hasattr(f, "arguments")
    assert not hasattr(f, "body")
    view = open_scope(f)
    assert isinstance(view, OpenForm)
    body, ((u, v),) = view
    assert body is u * v + w
    assert view.arguments != f.opened.arguments
    assert form(*view) is f
