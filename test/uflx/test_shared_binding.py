# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""The same lexical laws for form, tensor, sum and derivative binders."""

import pytest

from uflx._src.binding.scope import binding_signature
from uflx._src.binding.substitution import substitute
from uflx.algorithms import bottom_up, rewrite
from uflx.arithmetic import num
from uflx.binding import alpha_equivalent, occurs, substitute_values
from uflx.calculus import coordinate, directional_derivative, gradient
from uflx.forms import apply, form, function
from uflx.geometry import domain_map, euclidean_space, pull_back
from uflx.passes import apply_derivatives, apply_gradients, expand_applications, expand_pull_backs
from uflx.tensors import component_tensor, index, index_sum, tensor

from .spaces import space

V = space("shared-binding", None, scalar_type="real")
u, v, w, a = (function(V, name) for name in ("u", "v", "w", "a"))
i, j, k = (index(name) for name in ("i", "j", "k"))
vector = tensor((num(2), num(3)))


@pytest.fixture(params=["form", "tensor", "sum", "derivative"])
def binder(request):
    match request.param:
        case "form":
            return form(u * w, (u,)), form(v * w, (v,)), u
        case "tensor":
            return component_tensor(vector[i] * w, (i,)), component_tensor(vector[j] * w, (j,)), i
        case "sum":
            return index_sum(vector[i] * w, (i,)), index_sum(vector[j] * w, (j,)), i
        case "derivative":
            return directional_derivative(u * w, u, a, a), directional_derivative(v * w, v, a, a), u


def test_alpha_renaming_does_not_change_the_node(binder):
    node, renamed, old = binder
    assert node is renamed is node.canonical
    assert node.bound() != (old,)
    assert not occurs(old, node)
    assert occurs(w, node)


def test_unchanged_rewrites_do_not_construct_binders(binder, monkeypatch):
    node, _, old = binder

    def unexpected(self):
        pytest.fail("an unchanged rewrite constructed a new binder")

    monkeypatch.setattr(type(node), "_validate", unexpected)
    assert bottom_up(node, lambda child: child) is node
    assert rewrite(node, lambda child: child) is node
    assert substitute(node, {old: v}) is node
    assert substitute_values(node, {w: w}) is node


def test_rewrite_visits_grouped_derivative_operands_outside_the_scope():
    derivative = directional_derivative(u * v, (u, v), (u, v), (v, w))
    changed = bottom_up(derivative, lambda child: a if child is v else child)
    assert changed is directional_derivative(u * v, (u, v), (u, a), (a, w))


def test_substitution_does_not_replace_declarations(binder):
    node, _, old = binder
    (slot,) = node.bound()
    assert substitute(node, {slot: old}) is node
    assert substitute(node, {old: slot}) is node


def test_capture_avoidance_preserves_inserted_free_names(binder):
    node, _, old = binder
    inserted = old if old is u else vector[i]
    result = substitute(node, {w: inserted})
    assert len(result.bound()) == len(node.bound())
    assert result.bound() != node.bound()
    assert occurs(old, result)
    assert substitute(node, {w: inserted}) is result


def test_inserting_a_loose_slot_preserves_its_identity(binder):
    node, _, old = binder
    (slot,) = node.bound()
    inserted = slot if old is u else vector[slot]
    result = substitute(node, {w: inserted})
    assert bottom_up(node, lambda child: inserted if child is w else child) is result
    assert substitute_values(node, {w: inserted}) is result
    assert result.bound() != (slot,)
    assert occurs(slot, result)
    assert result.opened.body.second is inserted


@pytest.mark.parametrize("constructor", [component_tensor, index_sum])
def test_free_index_is_distinct_from_the_declaration(constructor):
    node = constructor(vector[i] * vector[j], (i,))
    assert node is constructor(vector[k] * vector[j], (k,))
    assert node.free_indices == ((j, 2),)


def test_index_swaps_preserve_ordered_extents():
    matrix = tensor((tensor((num(1), num(2), num(3))), tensor((num(4), num(5), num(6)))))
    node = component_tensor(matrix[i, j], (i, j))
    result = component_tensor(matrix[j, i], (j, i))
    assert node is result
    assert binding_signature(result) == (2, 3)
    with pytest.raises(ValueError):
        component_tensor(matrix[i, j], (i, i))


def test_derivative_point_and_direction_are_outside_the_renamed_scope():
    node = directional_derivative(u * u, u, v, v)
    assert node is directional_derivative(v * v, v, v, v)
    assert occurs(v, node)
    assert substitute(node, {v: w}) is directional_derivative(v * v, v, w, w)


def test_renaming_tuple_derivative_preserves_variable_order_and_evaluation_operands():
    node = directional_derivative(u * v, (u, v), (v, u), (w, a))
    assert node is directional_derivative(v * u, (v, u), (v, u), (w, a))
    assert node is not directional_derivative(v * u, (u, v), (v, u), (w, a))


def test_derivative_body_keeps_a_free_coefficient():
    node = directional_derivative(u * v, u, a, a)
    assert node is not directional_derivative(v * v, v, a, a)
    assert occurs(v, node)


def test_function_and_index_scopes_nest_without_a_special_rule():
    node = form(index_sum(u * vector[i], (i,)), (u,))
    renamed = form(index_sum(v * vector[j], (j,)), (v,))
    assert alpha_equivalent(node, renamed)
    inserted = substitute(node, {vector: tensor((u, w))})
    assert occurs(u, inserted)
    assert inserted.bound() != (u,)


def test_alpha_comparison_distinguishes_shadowing_of_shared_leaves():
    left = form(form(u, (v,)), (u,))
    right = form(form(u, (u,)), (v,))
    assert not alpha_equivalent(left, right)
    left = component_tensor(component_tensor(vector[i] * vector[j], (j,))[0], (i,))
    right = component_tensor(component_tensor(vector[i] * vector[j], (i,))[0], (j,))
    assert not alpha_equivalent(left, right)


def test_alpha_comparison_preserves_signatures_and_free_identity():
    other = function(space("other-binding", None, scalar_type="real"), "v")
    assert not alpha_equivalent(form(u, (u,)), form(other, (other,)))
    assert not alpha_equivalent(form(u * w, (u,)), form(v * a, (v,)))
    assert not alpha_equivalent(
        index_sum(vector[i], (i,)), index_sum(tensor((num(2), num(3), num(4)))[j], (j,))
    )


def test_alpha_comparison_handles_a_shared_dag():
    left, right = u, v
    for _ in range(24):
        left, right = left + left, right + right
    assert alpha_equivalent(form(left, (u,)), form(right, (v,)))


@pytest.mark.parametrize("bind", [component_tensor, index_sum])
def test_linear_rules_preserve_a_free_index_in_the_argument_or_direction(bind):
    f = bind(form(vector[i] * u, (u,)), (i,))
    applied = expand_applications(apply(f, (vector[i],)))
    assert alpha_equivalent(applied, bind(vector[j] * vector[i], (j,)))

    def vary(bound):
        expr = bind(vector[bound] * u, (bound,))
        return apply_derivatives(directional_derivative(expr, u, vector[i]))

    assert alpha_equivalent(vary(i), vary(j))
    assert applied.free_indices == vary(i).free_indices == ((i, 2),)


@pytest.mark.parametrize("bind", [component_tensor, index_sum])
def test_application_and_pullback_keep_an_inspected_index_free(bind):
    f = bind(form(vector[i] * u, (u,)), (i,))
    (saved,) = f.opened.indices
    applied = expand_applications(apply(f, (vector[saved],)))
    assert applied is bind(vector[j] * vector[saved], (j,))

    line = euclidean_space((1,))
    field = function(space("field", line, scalar_type="real"), "f")
    g = bind(vector[i] * field, (i,))
    (saved,) = g.opened.indices
    mapping = domain_map(line, coordinate(line) * vector[saved], line)
    pulled = expand_pull_backs(pull_back(g, mapping))
    assert pulled is bind(vector[j] * pull_back(field, mapping), (j,))


def test_spatial_partial_under_a_derivative_requires_fixed_point_and_direction():
    P = euclidean_space((1,))
    f = function(space("field", P, scalar_type="real"), "f")
    fixed = directional_derivative(f * f, f, v, w)
    assert apply_gradients(gradient(fixed, P)).value_shape == (1,)
    for point, direction in ((f, w), (v, f)):
        moving = directional_derivative(f * f, f, point, direction)
        with pytest.raises(TypeError, match="DirectionalDerivative"):
            apply_gradients(gradient(moving, P))
