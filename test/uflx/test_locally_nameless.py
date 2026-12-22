# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Compare experimental scopes against the named implementation."""

import pickle

import pytest

from uflx._src.binding.locally_nameless import (
    Bound,
    Free,
    Operation,
    Scope,
    abstract,
    instantiate,
    materialise,
    substitute,
)
from uflx.arithmetic import conjugate, num
from uflx.binding import alpha_equivalent, occurs, substitute_values
from uflx.calculus import directional_derivative
from uflx.forms import form, function, partial
from uflx.geometry import euclidean_space
from uflx.tensors import component_tensor, index, index_sum, tensor, transpose

from .spaces import space

V = euclidean_space()
x, y, z, w = (function(V, c) for c in "xyzw")
i, j = index("i"), index("j")
a = tensor((num(2), num(3)))
b = tensor((num(5), num(7), num(11)))


def test_interning_forgets_only_bound_names():
    s = abstract(form(x * w, (x,)))
    assert s is abstract(form(y * w, (y,)))
    assert s.body is Operation("Product", (Bound(0), Free(0)))
    assert s.captures == (w,)
    assert pickle.loads(pickle.dumps(s)) is s
    assert s is not abstract(form(x * z, (x,)))
    assert s.body is abstract(form(x * z, (x,))).body
    assert abstract(form(x, (x, y))) is not abstract(form(x, (y, x)))
    assert abstract(form(x, (x, y))) is not abstract(form(x, ((x, y),)))
    assert abstract(form(x, (x,))) is not abstract(form(x, (x, y)))


def test_free_insertion_changes_only_the_environment():
    f = form(x * w, (x,))
    s = abstract(f)
    result = substitute(s, {w: x, x: z})
    assert result.body is s.body
    assert result.captures == (x,)
    assert materialise(instantiate(result, (y,))) is y * x
    assert alpha_equivalent(materialise(result), substitute_values(f, {w: x}))
    assert occurs(x, materialise(result))


def test_nested_binders_keep_their_local_numbering():
    s = abstract(form(form(x * y + w, (y,)), (x,)))
    assert s.body.captures == (Bound(0), Free(0))
    inner = instantiate(s, (y,))
    assert inner.body is s.body.body
    assert inner.captures == (y, w)
    assert materialise(instantiate(inner, (x,))) is y * x + w
    assert alpha_equivalent(materialise(inner), form(y * z + w, (z,)))
    shadow = abstract(form(form(x, (x,)), (x,)))
    assert shadow is not abstract(form(form(x, (y,)), (x,)))
    assert instantiate(shadow, (z,)) is abstract(form(y, (y,)))


def test_supplied_expressions_remain_open_to_later_substitutions():
    f = form(x / y, (x, y))
    opened = instantiate(abstract(f), (y, x))
    assert materialise(opened) is partial(f, {x: y, y: x})
    term = instantiate(abstract(f), (y * w, z))
    assert materialise(substitute(term, {y: z, z: x})) is (z * w) / x


def test_index_capture_with_different_extents():
    summed = index_sum(a[i] * w, (i,))
    s = abstract(summed)
    assert s is abstract(index_sum(a[j] * w, (j,)))
    result = substitute(s, {w: b[i]})
    assert result.body is s.body
    out = materialise(result)
    assert out.free_indices == ((i, 3),)
    assert alpha_equivalent(out, substitute_values(summed, {w: b[i]}))
    assert materialise(instantiate(result, (j,))) is a[j] * b[i]


def test_derivative_only_binds_its_expression():
    d = directional_derivative(x * w, x, x, z)
    s = abstract(d)
    assert s.outside == (x, z)
    out = materialise(substitute(s, {x: y, z: w, w: x}))
    assert out.point is y and out.direction is w
    assert alpha_equivalent(out, directional_derivative(z * x, z, y, w))


def test_labels_are_opaque():
    tag = function(V, ("coefficient", x))
    assert materialise(instantiate(abstract(form(tag * x, (x,))), (y,))) is tag * y


@pytest.mark.parametrize(
    "expression",
    [
        form(x * y, ((x, y),)),
        form(form(x * y + w, (y,)), (x,)),
        form(index_sum(a[i] * x, (i,)), (x,)),
        component_tensor(a[i], (i, 3)),
        directional_derivative(x * x, x, x, w),
        transpose(function(euclidean_space((2, 3)), "A")),
    ],
)
def test_round_trip(expression):
    term = abstract(expression)
    rebuilt = materialise(term)
    assert alpha_equivalent(rebuilt, expression)
    assert abstract(rebuilt) is term


def test_conjugation_is_part_of_the_signature():
    C = space("complex", None, scalar_type="complex")
    u = function(C, "u")
    f = form(u, (conjugate(u),))
    assert abstract(f) is not abstract(form(u, (u,)))
    assert alpha_equivalent(materialise(abstract(f)), f)


def test_shared_expression_in_different_scopes():
    shared = x * y
    term = abstract(form(shared, (x,)) + form(shared, (y,)))
    first, second = term.arguments
    assert first.body is not second.body
    assert materialise(instantiate(first, (w,))) is w * y
    assert materialise(instantiate(second, (w,))) is x * w


def test_deep_shared_dag():
    expr = x
    for _ in range(1200):
        expr = expr + expr
    scope = abstract(form(expr, (x,)))
    result = materialise(instantiate(scope, (w,)))
    for _ in range(1200):
        assert result.first is result.second
        result = result.first
    assert result is w


def test_slot_validation():
    s = abstract(form(x, (x,)))
    with pytest.raises(ValueError, match="one value"):
        instantiate(s, ())
    with pytest.raises(ValueError, match="shape"):
        instantiate(s, (a,))
    with pytest.raises(TypeError, match="index"):
        instantiate(abstract(index_sum(a[i], (i,))), (x,))
    with pytest.raises(ValueError, match="slot"):
        materialise(Bound(0))
    assert isinstance(s, Scope)


def test_selector_identity_and_bound_identity_are_distinct():
    f = form(x * w, (x,))
    changed = substitute(abstract(f), {w: x})
    # A user-facing selector can still address the original slot.
    assigned = {x: y}
    values = tuple(assigned[name] for name in f.arguments)
    assert materialise(instantiate(changed, values)) is y * x
    # Export to ordinary named UFLx must give the binder another name.
    rebuilt = materialise(changed)
    assert rebuilt.arguments != f.arguments
    assert partial(rebuilt, {rebuilt.arguments[0]: y}) is y * x


def test_merging_free_names_preserves_meaning_but_may_change_the_environment():
    f = form(x * w + z, (x,))
    changed = substitute(abstract(f), {w: z})
    direct = abstract(form(x * z + z, (x,)))
    # Editing captures can leave two slots pointing at one value.
    assert changed.captures == (z, z)
    assert direct.captures == (z,)
    assert abstract(materialise(changed)) is direct
    assert materialise(instantiate(changed, (y,))) is y * z + z
