# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Identity contracts for factories, substitution and converging lowering paths."""

import pytest

from uflx import types
from uflx._src.binding.substitution import substitute
from uflx._src.geometry import _metric
from uflx._src.nodes import Index
from uflx._src.passes.lowering import lower_spatial
from uflx.arithmetic import add, multiply, num
from uflx.binding import alpha_equivalent, replace, substitute_values
from uflx.calculus import directional_derivative, gradient
from uflx.forms import apply, form, function, partial
from uflx.geometry import domain_map, jacobian
from uflx.nodes import EuclideanSpace, Zero
from uflx.passes import lower
from uflx.tensors import component_tensor, index, index_sum, matrix_product, tensor, transpose

from .spaces import space

P = EuclideanSpace((2,), "real")
V = space("identity-matrix", P, value_shape=(2, 2))
A, B, C = (function(V, label) for label in ("A", "B", "C"))
W = space("identity-coordinate", P, value_shape=(2,), scalar_type=types.ScalarType.real)
x, y = function(W, "x"), function(W, "y")
D, E = domain_map(P, x, P), domain_map(P, y, P)


@pytest.mark.parametrize(
    "factory",
    [
        transpose,
        lambda a: matrix_product(transpose(a), a),
        lambda a: add(a, a),
        lambda a: multiply(num(2), a),
    ],
    ids=["transpose", "matrix-product", "tensor-add", "scalar-multiply"],
)
def test_factory_and_substitution_share_the_same_node(factory):
    original = factory(A)
    expected = factory(B)
    assert factory(A) is original
    assert substitute(original, {A: B}) is expected
    assert substitute(substitute(original, {A: B}), {B: C}) is factory(C)


def test_derived_indices_allow_a_later_whole_expression_match():
    rebuilt = replace(transpose(A), {A: B})
    assert replace(rebuilt, {transpose(B): C}) is C

    # Bound axes no longer carry labels derived from the source matrix.
    values = substitute_values(transpose(A), {A: B})
    assert alpha_equivalent(values, rebuilt)
    assert values is rebuilt
    assert replace(values, {transpose(B): C}) is C


@pytest.mark.parametrize("factory", [jacobian, _metric])
def test_geometry_identity_follows_parameterisation(factory):
    original = factory(D)
    assert factory(D) is original
    assert substitute(original, {x: y}) is factory(E)


@pytest.mark.parametrize(
    "factory, source, target",
    [
        (
            lambda a: gradient(a * a, P),
            function(space("scalar", P), "u"),
            function(space("scalar", P), "v"),
        ),
        (lambda a: gradient(transpose(a), P), A, B),
        (lambda a: jacobian(domain_map(P, a, P)), x, y),
        (lambda a: _metric(domain_map(P, a, P)), x, y),
    ],
    ids=["scalar-gradient", "tensor-gradient", "jacobian", "metric"],
)
def test_lowering_paths_converge_structurally(factory, source, target):
    original = factory(source)
    lowered = lower_spatial(original)
    expected = lower_spatial(factory(target))
    assert lower_spatial(original) is lowered
    assert lower_spatial(lowered) is lowered
    assert lower_spatial(substitute(original, {source: target})) is expected
    assert substitute(lowered, {source: target}) is expected


def test_independent_intermediate_construction_shares_nodes():
    intermediate = transpose(A)
    first = matrix_product(intermediate, A)
    second = matrix_product(substitute(transpose(B), {B: A}), A)
    assert first is second
    assert add(first, second).first is first


def test_free_substitution_preserves_the_anonymous_slot():
    V = space("identity-scalar", None)
    u, v, w = (function(V, name) for name in ("u", "v", "w"))
    expression = form(u * v, (v,))
    renamed = substitute(expression, {u: v})
    assert substitute(expression, {u: v}) is renamed
    bound = renamed.opened.arguments[0]
    assert bound is not expression.opened.arguments[0]
    assert renamed.opened.expression is v * bound
    changed = substitute(renamed, {v: w})
    assert changed.opened.expression is w * changed.opened.arguments[0]
    # A fixed label still permits direct substitution of the named object itself.
    assert substitute(bound, {bound: w}) is w


def test_substitution_freshens_only_the_term_with_a_match():
    V = space("R", None, scalar_type=types.ScalarType.real)
    x, w, z = (function(V, name) for name in "xwz")
    F, H = form(x, (x,)), form(w * x, (x,))
    assert replace(F, {w: x}) is F
    result = replace(F + H, {w: x, z: x})
    assert result.first is F
    assert partial(result.first, {0: num(2)}) is num(2)
    assert result.second is replace(H, {w: x})
    (fresh,) = result.second.opened.arguments
    assert fresh is not x
    assert result.second.opened.expression is x * fresh


def test_substitution_uses_only_eligible_outermost_matches_in_scope():
    V = space("R", None, scalar_type=types.ScalarType.real)
    x, w, z = (function(V, name) for name in "xwz")
    body = w + z
    assert replace(form(x * body, (x,)), {body: num(3), w: x}) is form(x * num(3), (x,))
    nested = form(form(w, (w,)), (x,))
    assert replace(nested, {w: x}) is nested
    derivative = directional_derivative(x * x, x, w, num(1))
    assert replace(derivative, {w: x}) is directional_derivative(x * x, x, x, num(1))


def test_label_reconstruction_and_original_matches_under_a_binder():
    V = space("R", None, scalar_type=types.ScalarType.real)
    x, w = (function(V, name) for name in "xw")
    tagged_w = function(V, ("tag", w))
    tagged_x = function(V, ("tag", x))
    original = form(tagged_w, (x,))
    assert replace(original, {w: x}) is form(tagged_x, (x,))
    assert substitute_values(original, {w: x}) is original
    # Renaming x first would also rename x inside the key's label and lose the match.
    result = replace(form(x * tagged_x, (x,)), {tagged_x: x})
    (fresh,) = result.opened.arguments
    assert fresh is not x
    assert result.opened.expression is fresh * x


def test_rebinding_and_supplying_a_slot_preserve_the_free_coefficient():
    V = space("R", None, scalar_type=types.ScalarType.real)
    u, v = (function(V, name) for name in "uv")
    w = function(V, ("coefficient", u))
    original = form(u * w, (u,))
    rebound = form(v * w, (v,))
    assert rebound is original
    assert alpha_equivalent(original, rebound)

    a = num(2)
    for f in (original, rebound):
        assert lower(apply(f, (a,))) is a * w
    two_slots = form(u * v * w, (u, v))
    assert alpha_equivalent(partial(two_slots, {0: a}), form(a * v * w, (v,)))
    assert replace(w, {u: a}) is function(V, ("coefficient", a))


def test_capture_avoidance_and_explicit_replacement_in_the_same_label():
    V = space("R", None, scalar_type=types.ScalarType.real)
    u, v = (function(V, name) for name in "uv")
    coefficient = function(V, ("coefficient", u, v))
    f = form(u * v * coefficient, (v,))
    result = replace(f, {u: v})
    (fresh,) = result.opened.arguments
    assert fresh is not v
    assert result.opened.expression is v * fresh * function(V, ("coefficient", v, v))


@pytest.mark.parametrize("substitution", [replace, substitute_values])
def test_index_substitution_freshens_for_a_used_zero_family_index(substitution):
    i, j, k = (index(name) for name in "ijk")
    summed = index_sum(Zero((), ((i, 2), (j, 2)), (), types.ScalarType.real), (i,))
    assert substitution(summed, {k: i}) is summed
    result = substitution(summed, {j: i})
    assert result.opened.indices != (i,)
    assert result.free_indices == ((i, 2),)


def test_derived_index_dependencies_rewrite_without_changing_layout():
    i = index(("uflx.transpose", A, 0))
    assert substitute(i, {A: B}) is Index(("uflx.transpose", B, 0))


def test_rebuilt_component_indices_keep_distinct_axes():
    i, j = (index(("test.axis", field, 0)) for field in (A, B))
    a = tensor((num(2), num(3)))
    b = tensor((num(5), num(7), num(11)))
    out = replace(component_tensor(a[i] * b[j], (i, j)), {A: B})

    p, q = out.opened.indices
    assert p is not q
    assert out.value_shape == (2, 3)
    assert out.opened.expression is a[p] * b[q]


def test_rebuilt_sum_index_is_fresh_for_inserted_values():
    i, j = (index(("test.axis", field, 0)) for field in (A, B))
    a = tensor((num(2), num(3)))
    b = tensor((num(5), num(7), num(11)))
    w = function(space("scalar", None, scalar_type="real"), "w")
    out = replace(index_sum(a[i] * w, (i,)), {A: B, w: b[j]})

    (p,) = out.opened.indices
    assert out.free_indices == ((j, 3),)
    assert out.opened.expression is a[p] * b[j]


def test_rebuilt_sum_index_can_reuse_a_name_removed_by_a_whole_node_match():
    i, j = (index(("test.axis", field, 0)) for field in (A, B))
    a = tensor((num(2), num(3)))
    body = index_sum(a[i] * a[j], (i,))
    assert replace(body, {A: B, a[j]: num(7)}) is index_sum(a[j] * num(7), (j,))
