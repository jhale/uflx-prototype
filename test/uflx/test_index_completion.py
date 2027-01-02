# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Free families are restored at the result boundary and consumed by binders."""

import pytest

from uflx._src.algorithms.completion import complete_indices
from uflx._src.nodes import Zero
from uflx.algorithms import rewrite
from uflx.arithmetic import num
from uflx.calculus import directional_derivative
from uflx.forms import apply, compose, operator, variable
from uflx.passes import apply_derivatives, expand_applications
from uflx.spaces import euclidean_space
from uflx.tensors import component_tensor, index, index_sum, tensor

from .spaces import space


@pytest.mark.parametrize("n", [0, 1, 3])
def test_unused_argument_repeats_directly_at_the_binder(n):
    x = variable("x", euclidean_space())
    a = variable("a", euclidean_space(n))
    i = index("i")
    constant = operator(num(2), x)
    entry = apply(constant, a[i])

    assert expand_applications(entry).free_indices == ((i, n),)
    assert expand_applications(index_sum(entry, i)) is index_sum(num(2), n)
    assert expand_applications(component_tensor(entry, i)) is component_tensor(num(2), n)


def test_unused_index_survives_partial_application_and_composition():
    x, y = (variable(name, euclidean_space()) for name in "xy")
    a = variable("a", euclidean_space(3))
    i = index("i")

    partial = expand_applications(apply(operator(y, x, y), a[i]))
    assert partial is operator(component_tensor(y, 3)[i], y)

    composed = compose(operator(num(2), x), operator(a[i] * y, y))
    assert composed is operator(component_tensor(num(2), 3)[i], y)


@pytest.mark.parametrize("kind", ["real", "complex"])
def test_derivative_restores_only_externally_visible_point_indices(kind):
    u = variable("u", space("family-point", None, scalar_type=kind))
    k = index("k")
    a = tensor((num(2), num(3)))[k]
    derivative = directional_derivative(u, u, num(1), at=a)
    constant = apply_derivatives(directional_derivative(u, u, num(1)))
    assert constant.scalar_type == kind
    assert constant.free_indices == ()

    assert apply_derivatives(derivative).free_indices == ((k, 2),)
    assert apply_derivatives(component_tensor(derivative, k)) is component_tensor(constant, 2)

    total = apply_derivatives(index_sum(derivative, k))
    assert total.extents == (2,)
    assert total.opened.body is constant
    assert total.free_indices == ()


def test_lost_axis_becomes_repetition_in_its_original_position():
    from uflx.nodes import Indexed

    i, j, k = map(index, "ijk")
    a = tensor((num(2), num(3)))
    b = tensor((num(4), num(5), num(6)))
    body = a[i] * b[j] + a[k]
    original = component_tensor(body, j, 4, i)

    def replace_b(entry):
        if isinstance(entry, Indexed) and entry.expression is b:
            return num(7)

        return entry

    out = rewrite(original, replace_b)
    assert out is component_tensor(a[i] * num(7) + a[k], 3, 4, i)
    assert out.free_indices == ((k, 2),)


def test_rewrite_does_not_restore_an_index_inside_a_sum():
    from uflx.nodes import Indexed

    i = index("i")
    a = tensor((num(2), num(3)))
    total = index_sum(a[i] + num(1), i)
    out = rewrite(total, lambda e: num(7) if isinstance(e, Indexed) else e)

    assert out.opened.body is num(7) + num(1)
    assert out.extents == (2,)

    with pytest.raises(ValueError, match="introduces an index"):
        rewrite(total, lambda e: a[i] if isinstance(e, Indexed) else e)


def test_completion_is_idempotent_and_accepts_reordered_indices():
    i, j = index("i"), index("j")
    original = Zero((), ((i, 2), (j, 3)), (), "real")
    out = complete_indices(original, num(1))
    assert out.free_indices == original.free_indices
    assert complete_indices(original, out) is out
    reordered = Zero((), ((j, 3), (i, 2)), (), "real")
    assert complete_indices(original, reordered) is reordered


@pytest.mark.parametrize("kind", ["extra", "extent", "shape", "arity"])
def test_completion_rejects_incompatible_replacements(kind):
    i, j = index("i"), index("j")
    original = Zero((), ((i, 2),), (), "real")
    replacement = {
        "extra": Zero((), ((j, 2),), (), "real"),
        "extent": Zero((), ((i, 3),), (), "real"),
        "shape": Zero((2,), ((i, 2),), (), "real"),
        "arity": Zero((), ((i, 2),), (space("slot", None),), "real"),
    }[kind]
    with pytest.raises(ValueError):
        complete_indices(original, replacement)


def test_free_index_extents_must_agree():
    from uflx._src.nodes.static import free_indices

    i = index("i")
    a = tensor((num(1), num(2)))[i]
    b = tensor((num(1), num(2), num(3)))[i]
    for operands in ((a, b), (b, a)):
        with pytest.raises(ValueError, match="inconsistent extents"):
            free_indices(*operands)
