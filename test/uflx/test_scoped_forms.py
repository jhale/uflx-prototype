# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Exercise the opt-in interface using only public operations."""

import pytest

from uflx import scoped
from uflx.arithmetic import conjugate
from uflx.binding import alpha_equivalent, occurs
from uflx.calculus import directional_derivative
from uflx.forms import form, function
from uflx.geometry import euclidean_space
from uflx.passes import expand_applications
from uflx.tensors import component_tensor, index, index_sum, tensor

from .spaces import space

V = euclidean_space()
x, y, z, w = (function(V, c) for c in "xyzw")


def test_preserve_selectors_when_replacement_makes_one_free():
    f = scoped.form(x * w, (x,))
    assert f.expression is x * w
    assert f.named is form(x * w, (x,))
    assert f.arguments == (x,)
    assert f.argument_spaces == (V,)
    assert f.free_functions == (w,)
    assert scoped.replace(f, {y: x}) is f

    g = scoped.replace(f, {w: x})
    assert g.arguments == g.free_functions == (x,)
    assert g.scope.expression.first is f.scope.expression.first
    (bound,) = g.named.arguments
    assert bound is not x
    assert g.expression is bound * x
    assert scoped.partial(g, {x: y}) is y * x
    assert expand_applications(scoped.apply(g, (y,))) is y * x
    assert scoped.partial(scoped.replace(g, {x: z}), {x: y}) is y * z
    with pytest.raises(ValueError, match="selector"):
        scoped.partial(g, {bound: w})


def test_grouping_swaps_and_retained_capture():
    f = scoped.form(x * y + z, ((x, y), z))
    assert scoped.partial(f, {}) is f
    assert scoped.partial(f, {(x, y): (y, x), z: w}) is y * x + w
    with pytest.raises(ValueError, match="selector"):
        scoped.partial(f, {x: w})
    with pytest.raises(ValueError, match="grouping"):
        scoped.partial(f, {(x, y): w})
    g = scoped.partial(f, {(x, y): (z, w)})
    assert g.arguments == g.free_functions[:1] == (z,)
    assert g.free_functions == (z, w)
    assert scoped.partial(g, {z: x}) is z * w + x


def test_conjugation_and_unused_family():
    C = space("complex", None, scalar_type="complex")
    a, b = function(C, "a"), function(C, "b")
    f = scoped.form(a, (conjugate(a),))
    assert scoped.partial(f, {conjugate(a): b}) is conjugate(b)
    i = index("i")
    value = tensor((x, y))[i]
    assert scoped.partial(scoped.form(w, (x,)), {x: value}).free_indices == ((i, 2),)


def test_name_occurs_both_free_and_bound_in_a_builder():
    free = x
    f = scoped.form(V, lambda x: x * free)
    assert f.arguments == f.free_functions == (free,)
    assert scoped.partial(f, {free: y}) is y * free
    assert f.scope is scoped.form(y * free, (y,)).scope
    assert "Bound(" not in repr(f) and "Free(" not in repr(f)


def test_nested_builders_are_evaluated_once():
    calls = []

    def outer(a):
        calls.append(a)
        return scoped.form(V, lambda b: a / b)

    f = scoped.form(V, outer)
    assert len(calls) == 1
    assert f.argument_spaces == (V, V)
    assert f.free_functions == ()
    assert expand_applications(scoped.apply(f, (x, y))) is y / x
    assert expand_applications(scoped.apply(f, (z, w))) is w / z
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
    assert scoped.form((V, V), lambda x, y: x + y).named is form(x + y, (x, y))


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
    f = scoped.form(x * (w + y), (x,))
    assert scoped.replace(f, {w + y: z, w: x}).expression is x * z
    plane = euclidean_space((2,))
    g = scoped.replace(scoped.form(x, (x,)), {V: plane})
    assert g.argument_spaces == (plane,)
    assert g.arguments == (function(plane, "x"),)
    assert scoped.partial(g, {g.arguments[0]: tensor((y, z))}) is tensor((y, z))


def test_a_previous_builders_declaration_is_free_in_the_next_builder():
    v = tensor((x, y))
    (old,) = scoped.index_sum(lambda i: v[i]).indices
    summed = scoped.index_sum(lambda i: v[i] * v[old])
    assert summed.free_indices == ((old, 2),)
    assert summed.indices != (old,)

    original = scoped.directional_derivative(lambda u: u * u, at=x, direction=y)
    saved = original.variable
    second = scoped.directional_derivative(lambda u: u * saved, at=x, direction=y)
    assert occurs(saved, second)
    assert second.variable is not saved
