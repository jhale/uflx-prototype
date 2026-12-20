# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

import pytest

from uflx.algorithms import alpha_equivalent, argument_leaves
from uflx.calculus import directional_derivative
from uflx.forms import apply, dual_space, form, function, partial, rebind, symmetric
from uflx.geometry import euclidean_space
from uflx.nodes import Complex, Function, Integer
from uflx.passes import apply_derivatives, expand_applications


def test_nested_function_argument():
    R = euclidean_space()
    X = ((euclidean_space((2,)), R), R)
    x = function(X, "x")
    y = function(X, "y")
    (u, p), q = x
    (v, r), s = y
    assert x == function(X, "x")
    assert p == function(R, ("uflx.function", "x", (0, 1)))
    assert q == function(R, ("uflx.function", "x", (1,)))
    assert p != q
    F = form(u[0] + p + q, (x,))
    assert F.argument_spaces == (X,)
    assert expand_applications(apply(F, (y,))) == v[0] + r + s
    assert apply_derivatives(directional_derivative(p * q, x, y)) == r * q + p * s
    assert function(dual_space(X), "L").argument_spaces == (X,)


def test_tuple_grouping_determines_arity():
    R = euclidean_space()
    x = function((R, R), ("state", 1))
    u, v = x
    assert form(u + v, (x,)).argument_spaces == ((R, R),)
    assert form(u * v, x).argument_spaces == (R, R)


def test_repeated_subtree_uses_the_full_path():
    R = euclidean_space()
    pair = (R, R)
    label = ("state", ("step", 3))
    X = (pair, R, pair)
    x = function(X, label)
    paths = ((0, 0), (0, 1), (1,), (2, 0), (2, 1))
    leaves = argument_leaves(x)
    assert leaves == tuple(Function(R, ("uflx.function", label, path)) for path in paths)
    assert len(set(leaves)) == len(paths)
    assert function(R, label) == Function(R, label)
    assert set(leaves).isdisjoint(argument_leaves(function(X, ("state", ("step", 4)))))


def test_tuple_retains_symmetric_and_map_valued_spaces():
    R = euclidean_space()
    S = symmetric(euclidean_space((2, 2)))
    X = (S, dual_space((S, R)))
    stress, load = function(X, "state")
    assert stress.space == S
    assert stress.value_shape == (2, 2)
    assert load.argument_spaces == ((S, R),)
    pressure = function(R, "p")
    assert apply(load, ((stress, pressure),)).argument_spaces == ()


def test_rebind_preserves_free_leaves_and_member_order():
    R = euclidean_space()
    X = (R, (R, R))
    x, y = function(X, "x"), function(X, "y")
    a, (b, c) = x
    u, (v, w) = y
    coefficient, _ = function(X, "coefficient")
    F = form(a + coefficient * b + c, (x,))
    renamed = rebind(F, {x: y})
    assert renamed == form(u + coefficient * v + w, (y,))
    assert alpha_equivalent(F, renamed)
    assert not alpha_equivalent(F, form(u + coefficient * w + v, (y,)))


def test_partial_substitution_of_a_complete_slot_is_simultaneous():
    R = euclidean_space()
    X = (R, R)
    x, y = function(X, "x"), function(X, "y")
    a, b = x
    u, v = y
    F = form(a * u + b * v, (x, y))
    assert partial(F, {x: (b, a)}) == form(b * u + a * v, (y,))
    assert partial(F, {x: y, y: x}) == u * a + v * b
    with pytest.raises(ValueError, match="retained argument"):
        partial(F, {x: (b, u)})
    with pytest.raises(ValueError, match="outer argument"):
        partial(F, {a: u})


def test_same_leaves_with_different_grouping_are_incompatible():
    R = euclidean_space()
    x = function(((R, R), R), "x")
    y = function((R, (R, R)), "y")
    (a, b), c = x
    F = form(a + b + c, (x,))
    with pytest.raises(ValueError, match="grouping"):
        apply(F, (y,))
    with pytest.raises(ValueError, match="grouping"):
        rebind(F, {x: y})
    with pytest.raises(ValueError, match="grouping"):
        directional_derivative(a * b * c, x, y)


def test_complex_tuple_accepts_real_values_at_individual_leaves():
    C = euclidean_space(scalar_type="complex")
    x = function((C, C), "z")
    a, b = x
    u = function(euclidean_space(), "u")
    v = function(C, "v")
    F = form(a + b, (x,))
    result = expand_applications(apply(F, ((u, v),)))
    assert result.scalar_type == "complex"
    assert result == Complex(Integer(1), Integer(0)) * u + v


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("size", [0, 1])
def test_each_tuple_requires_two_or_more_members(nested, size):
    R = euclidean_space()
    invalid = (R,) * size
    with pytest.raises(ValueError, match="at least two"):
        function((R, invalid) if nested else invalid, "x")


def test_scalar_type_must_agree_across_valid_subtrees():
    R = euclidean_space()
    C = euclidean_space(scalar_type="complex")
    with pytest.raises(ValueError, match="one scalar type"):
        function(((R, R), (C, C)), "x")
