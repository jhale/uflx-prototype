# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Explicit declarations, partial application and capture avoidance."""

from functools import Placeholder

import pytest

from uflx.arithmetic import conjugate
from uflx.binding import occurs, replace
from uflx.calculus import directional_derivative
from uflx.forms import apply, operator, variable
from uflx.passes import expand_applications
from uflx.spaces import euclidean_space
from uflx.tensors import component_tensor, index, index_sum, tensor

from .spaces import space

V = euclidean_space()
x, y, z, w = (variable(c, V) for c in "xyzw")


def test_replacement_and_application_do_not_capture_a_free_argument_name():
    f = operator(x * w, x)
    assert f.argument_spaces == (V,)
    assert f.free_variables == (w,)
    assert replace(f, {y: x}) is f

    g = replace(f, {w: x})
    assert g.free_variables == (x,)
    assert g.opened.body.first is not f.opened.body.first
    assert g.opened.body is g.opened.arguments[0] * x
    assert expand_applications(apply(g, y)) is y * x
    assert expand_applications(apply(replace(g, {x: z}), y)) is y * z


@pytest.mark.parametrize("bad", [None, True, 0.0, "0", (), (x,), {0: x}])
def test_invalid_positional_values(bad):
    with pytest.raises(TypeError):
        apply(operator(x, x), bad)


def test_too_many_slots():
    with pytest.raises(ValueError, match="too many"):
        apply(operator(operator(x + y, y), x), z, w, Placeholder)


def test_grouping_swaps_and_retained_capture():
    f = operator(x * y + z, (x, y), z)
    assert apply(f) is f
    assert expand_applications(apply(f, (y, x), w)) is y * x + w
    with pytest.raises(ValueError, match="grouping"):
        expand_applications(apply(f, w))
    g = expand_applications(apply(f, (z, w)))
    assert g.free_variables == (z, w)
    assert expand_applications(apply(g, x)) is z * w + x


def test_conjugation_and_unused_family():
    C = space("complex", None, scalar_type="complex")
    a, b = variable("a", C), variable("b", C)
    f = operator(a, conjugate(a))
    assert f.opened.slots == (f.bound(),)
    assert expand_applications(apply(f, b)) is conjugate(b)
    i = index("i")
    value = tensor((x, y))[i]
    result = expand_applications(apply(operator(w, x), value))
    assert result is w
    assert component_tensor(result, *value.free_indices) is component_tensor(w, 2)


def test_renaming_a_bound_argument_preserves_the_free_coefficient():
    f = operator(y * x, y)
    assert f.free_variables == (x,)
    assert expand_applications(apply(f, w)) is w * x
    assert f is operator(z * x, z)


def test_nested_forms_take_inherited_arguments_first():
    f = operator(operator(x / y, y), x)
    assert f.argument_spaces == (V, V)
    assert f.opened.slots == (f.bound(),)
    assert f.free_variables == ()
    assert expand_applications(apply(f, x, y)) is y / x
    assert expand_applications(apply(f, z, w)) is w / z


@pytest.mark.parametrize("bind", [operator, index_sum, component_tensor])
def test_binders_require_an_expression(bind):
    with pytest.raises(TypeError, match="expression"):
        bind(lambda u: u)


def test_directional_derivative_requires_an_explicit_variable():
    with pytest.raises(TypeError):
        directional_derivative(lambda s: s * s, at=x, direction=y)

    with pytest.raises(TypeError):
        directional_derivative(x * x, x, z, y)


def test_index_renaming_preserves_axis_order_and_nesting():
    a, b = tensor((x, y)), tensor((z, w, x))
    i, j = index("i"), index("j")
    matrix = component_tensor(a[i] * b[j], i, j)
    assert matrix is component_tensor(a[j] * b[i], j, i)
    nested = index_sum(index_sum(a[i] * b[j], j), i)
    assert nested is index_sum(index_sum(a[j] * b[i], i), j)


def test_directional_derivative_keeps_a_free_factor_equal_to_the_point():
    d = directional_derivative(z * x, z, y, at=x)
    assert d.opened.body is d.opened.variable * x
    assert occurs(x, d)


def test_structural_replacements_still_see_composite_keys_and_spaces():
    f = operator(x * (w + y), x)
    g = replace(f, {w + y: z, w: x})
    assert expand_applications(apply(g, x)) is x * z
    plane = euclidean_space(2)
    g = replace(operator(x, x), {V: plane})
    assert g.argument_spaces == (plane,)
    assert expand_applications(apply(g, tensor((y, z)))) is tensor((y, z))


def test_opened_index_stays_free_in_another_sum():
    v = tensor((x, y))
    i = index("i")
    (old,) = index_sum(v[i], i).opened.indices
    summed = index_sum(v[i] * v[old], i)
    assert summed.free_indices == ((old, 2),)
    assert summed.opened.indices != (old,)


def test_opened_derivative_variable_stays_free_in_another_derivative():
    original = directional_derivative(z * z, z, y, at=x)
    saved = original.opened.variable
    second = directional_derivative(z * saved, z, y, at=x)
    assert occurs(saved, second)
    assert second.opened.variable is not saved


def test_open_argument_cannot_capture_a_reference_in_a_supplied_value():
    f = operator(x * y, x, y)
    other = operator(y - x, x, y)
    detached = other.opened.arguments[1]
    staged = expand_applications(apply(f, detached + w))
    assert occurs(detached, staged)
    assert staged.free_variables == (detached, w)
    assert expand_applications(apply(staged, y)) is (detached + w) * y


def test_renamed_forms_share_one_canonical_graph():
    f = operator(x * y + w, x, y)
    assert f is operator(y * z + w, y, z)
    assert expand_applications(apply(f, z)) is operator(z * y + w, y)
    assert expand_applications(apply(f, Placeholder, z)) is operator(x * z + w, x)


def test_forms_can_close_over_an_existing_form_or_a_detached_slot():
    inner = operator(y * w, y)
    outer = operator(x * inner, x)
    assert outer.opened.body.second is inner
    assert expand_applications(apply(outer, Placeholder, z)) is z * inner

    old = inner.opened.arguments[0]
    f = operator(x * old, x)
    assert f.opened.arguments[0] is not old
    assert expand_applications(apply(f, z)) is z * old


def test_outer_slot_is_visible_in_prebuilt_and_nested_forms():
    inner = operator(x * y, y)
    f = operator(inner, x)
    assert f is operator(operator(z * w, w), z)
    assert expand_applications(apply(f, Placeholder, w)) is operator(w * y, y)
    value = apply(inner, z)
    assert expand_applications(apply(f, Placeholder, value)) is operator(x * z * y, y)


def test_closed_form_survives_wrapping_without_renumbering():
    f = operator(x, x)
    for _ in range(64):
        previous = f
        f = operator(apply(previous, x), x)
        assert f.opened.body.operator is previous
        assert f.opened.arguments[0] is not previous.opened.arguments[0]
    assert expand_applications(apply(f, z)) is z


def test_one_mixed_slot_and_two_separate_slots():
    mixed = operator(x + y, (x, y))
    assert mixed.argument_spaces == ((V, V),)
    assert expand_applications(apply(mixed, (z, w))) is z + w

    separate = operator(x * y, x, y)
    assert separate.argument_spaces == (V, V)
    assert expand_applications(apply(separate, z, w)) is z * w


def test_open_slots_flatten_each_argument_independently():
    f = operator((x + y + z) * w, ((x, y), z), w)
    ((a, b), c), d = f.opened.arguments
    assert f.opened.slots == ((a, b, c), (d,))
    assert f.bound() == (a, b, c, d)
    assert operator(x).opened.slots == ()


def test_partial_preserves_product_argument_grouping():
    f = operator(x * y + z, (x, y), z)
    assert expand_applications(apply(f, (z, w))) is operator(z * w + x, x)


def test_form_view_keeps_the_body_and_grouped_arguments_together():
    from uflx.binding import open_scope
    from uflx.types import OpenOperator

    f = operator(x * y + w, (x, y))
    assert not hasattr(f, "expression")
    assert not hasattr(f, "arguments")
    assert not hasattr(f, "body")
    view = open_scope(f)
    assert isinstance(view, OpenOperator)
    body, ((u, v),) = view
    assert body is u * v + w
    assert view.arguments != f.opened.arguments
    assert operator(view.body, *view.arguments) is f
