# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""The same lexical laws for form, tensor, sum and derivative binders."""

import pytest

from uflx._src.binding.scope import binding_signature
from uflx.algorithms import bottom_up, rewrite
from uflx.arithmetic import num
from uflx.binding import occurs, replace, value_substitution
from uflx.calculus import coordinate, directional_derivative, gradient
from uflx.forms import apply, operator, variable
from uflx.geometry import Coordinates, pull_back
from uflx.passes import apply_derivatives, apply_gradients, expand_applications, expand_pull_backs
from uflx.spaces import euclidean_space
from uflx.tensors import component_tensor, index, index_sum, tensor

from .spaces import space

V = space("shared-binding", None, scalar_type="real")
u, v, w, a = (variable(name, V) for name in ("u", "v", "w", "a"))
i, j, k = (index(name) for name in ("i", "j", "k"))
vector = tensor((num(2), num(3)))


@pytest.fixture(params=["operator", "tensor", "sum", "derivative"])
def binder(request):
    match request.param:
        case "operator":
            return operator(u * w, u), operator(v * w, v), u
        case "tensor":
            return component_tensor(vector[i] * w, i), component_tensor(vector[j] * w, j), i
        case "sum":
            return index_sum(vector[i] * w, i), index_sum(vector[j] * w, j), i
        case "derivative":
            return (
                directional_derivative(u * w, u, a, at=a),
                directional_derivative(v * w, v, a, at=a),
                u,
            )


def test_alpha_renaming_does_not_change_the_node(binder):
    node, renamed, old = binder
    assert node is renamed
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
    assert replace(node, {old: v}) is node
    assert value_substitution({w: w})(node) is node


def test_rewrite_visits_grouped_derivative_operands_outside_the_scope():
    derivative = directional_derivative(u * v, (u, v), (v, w), at=(u, v))
    changed = bottom_up(derivative, lambda child: a if child is v else child)
    assert changed is directional_derivative(u * v, (u, v), (a, w), at=(u, a))


def test_substitution_does_not_replace_declarations(binder):
    node, _, old = binder
    (slot,) = node.bound()
    assert replace(node, {slot: old}) is node
    assert replace(node, {old: slot}) is node


def test_capture_avoidance_preserves_inserted_free_names(binder):
    node, _, old = binder
    inserted = old if old is u else vector[i]
    result = replace(node, {w: inserted})
    assert len(result.bound()) == len(node.bound())
    assert result.bound() != node.bound()
    assert occurs(old, result)
    assert replace(node, {w: inserted}) is result


def test_inserting_a_loose_slot_preserves_its_identity(binder):
    node, _, old = binder
    (slot,) = node.bound()
    inserted = slot if old is u else vector[slot]
    result = replace(node, {w: inserted})
    assert bottom_up(node, lambda child: inserted if child is w else child) is result
    assert value_substitution({w: inserted})(node) is result
    assert result.bound() != (slot,)
    assert occurs(slot, result)
    assert result.opened.body.second is inserted


@pytest.mark.parametrize("constructor", [component_tensor, index_sum])
def test_free_index_is_distinct_from_the_declaration(constructor):
    node = constructor(vector[i] * vector[j], i)
    assert node is constructor(vector[k] * vector[j], k)
    assert node.free_indices == ((j, 2),)


def test_index_swaps_preserve_ordered_extents():
    matrix = tensor((tensor((num(1), num(2), num(3))), tensor((num(4), num(5), num(6)))))
    node = component_tensor(matrix[i, j], i, j)
    result = component_tensor(matrix[j, i], j, i)
    assert node is result
    assert binding_signature(result) == (2, 3)
    with pytest.raises(ValueError):
        component_tensor(matrix[i, j], i, i)


def test_derivative_point_and_direction_are_outside_the_renamed_scope():
    node = directional_derivative(u * u, u, v, at=v)
    assert node is directional_derivative(v * v, v, v, at=v)
    assert occurs(v, node)
    assert replace(node, {v: w}) is directional_derivative(v * v, v, w, at=w)


def test_renaming_tuple_derivative_preserves_variable_order_and_evaluation_operands():
    node = directional_derivative(u * v, (u, v), (w, a), at=(v, u))
    assert node is directional_derivative(v * u, (v, u), (w, a), at=(v, u))
    assert node is not directional_derivative(v * u, (u, v), (w, a), at=(v, u))


def test_derivative_body_keeps_a_free_coefficient():
    node = directional_derivative(u * v, u, a, at=a)
    assert node is not directional_derivative(v * v, v, a, at=a)
    assert occurs(v, node)


def test_function_and_index_scopes_nest_without_a_special_rule():
    node = operator(index_sum(u * vector[i], i), u)
    renamed = operator(index_sum(v * vector[j], j), v)
    assert node is renamed
    inserted = replace(node, {vector: tensor((u, w))})
    assert occurs(u, inserted)
    assert inserted.bound() != (u,)


def test_alpha_comparison_distinguishes_shadowing_of_shared_leaves():
    left = operator(operator(u, v), u)
    right = operator(operator(u, u), v)
    assert left is not right
    left = component_tensor(component_tensor(vector[i] * vector[j], j)[0], i)
    right = component_tensor(component_tensor(vector[i] * vector[j], i)[0], j)
    assert left is not right


def test_alpha_comparison_preserves_signatures_and_free_identity():
    other = variable("v", space("other-binding", None, scalar_type="real"))
    assert operator(u, u) is not operator(other, other)
    assert operator(u * w, u) is not operator(v * a, v)
    assert index_sum(vector[i], i) is not index_sum(tensor((num(2), num(3), num(4)))[j], j)


def test_alpha_comparison_handles_a_shared_dag():
    left, right = u, v
    for _ in range(24):
        left, right = left + left, right + right
    assert operator(left, u) is operator(right, v)


@pytest.mark.parametrize("bind", [component_tensor, index_sum])
def test_linear_rules_preserve_a_free_index_in_the_argument_or_direction(bind):
    f = bind(operator(vector[i] * u, u), i)
    applied = expand_applications(apply(f, vector[i]))
    assert applied is bind(vector[j] * vector[i], j)

    def vary(bound):
        expr = bind(vector[bound] * u, bound)
        return apply_derivatives(directional_derivative(expr, u, vector[i]))

    assert vary(i) is vary(j)
    assert applied.free_indices == vary(i).free_indices == ((i, 2),)


@pytest.mark.parametrize("bind", [component_tensor, index_sum])
def test_application_and_pullback_keep_an_inspected_index_free(bind):
    f = bind(operator(vector[i] * u, u), i)
    (saved,) = f.opened.indices
    applied = expand_applications(apply(f, vector[saved]))
    assert applied is bind(vector[j] * vector[saved], j)

    line = euclidean_space(1)
    field = variable("f", space("field", line, scalar_type="real"))
    g = bind(vector[i] * field, i)
    (saved,) = g.opened.indices
    mapping = Coordinates(line, coordinate(line) * vector[saved], line)
    pulled = expand_pull_backs(pull_back(g, mapping))
    assert pulled is bind(vector[j] * pull_back(field, mapping), j)


def test_spatial_partial_under_a_derivative_requires_fixed_point_and_direction():
    P = euclidean_space(1)
    f = variable("f", space("field", P, scalar_type="real"))
    fixed = directional_derivative(f * f, f, w, at=v)
    assert apply_gradients(gradient(fixed, P)).value_shape == (1,)
    for point, direction in ((f, w), (v, f)):
        moving = directional_derivative(f * f, f, direction, at=point)
        with pytest.raises(TypeError, match="DirectionalDerivative"):
            apply_gradients(gradient(moving, P))
