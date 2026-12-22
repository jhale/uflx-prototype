# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Check canonical slots, named selectors and graph sharing."""

import gc
import pickle
import weakref

import pytest

from uflx._src.binding import locally_nameless
from uflx._src.binding.locally_nameless import (
    Bound,
    abstract,
    instantiate,
    substitute,
)
from uflx.algorithms import bottom_up, walk
from uflx.arithmetic import conjugate, num
from uflx.binding import alpha_equivalent, occurs, substitute_values
from uflx.calculus import directional_derivative
from uflx.forms import apply, form, function, partial
from uflx.geometry import euclidean_space
from uflx.nodes import Product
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
    slot = function(V, (Bound(0, 0),))
    assert s is form(slot * w, (slot,))
    assert s.expression.second is w
    assert pickle.loads(pickle.dumps(s)) is s
    assert s is not abstract(form(x * z, (x,)))
    assert s.expression.first is abstract(form(x * z, (x,))).expression.first
    assert abstract(form(x, (x, y))) is not abstract(form(x, (y, x)))
    assert abstract(form(x, (x, y))) is not abstract(form(x, ((x, y),)))
    assert abstract(form(x, (x,))) is not abstract(form(x, (x, y)))


def test_free_insertion_preserves_bound_occurrences():
    f = form(x * w, (x,))
    s = abstract(f)
    result = substitute(s, {w: x, x: z})
    assert result.expression.first is s.expression.first
    assert result.expression.second is x
    assert instantiate(result, (y,)) is y * x
    assert alpha_equivalent(result, substitute_values(f, {w: x}))
    assert occurs(x, result)


def test_nested_binders_rebase_their_levels_on_opening():
    s = abstract(form(form(x * y + w, (y,)), (x,)))
    assert s.arguments == (function(V, (Bound(0, 0),)),)
    assert s.expression.arguments == (function(V, (Bound(1, 0),)),)
    inner = instantiate(s, (y,))
    assert inner is abstract(form(y * x + w, (x,)))
    assert instantiate(inner, (x,)) is y * x + w
    assert alpha_equivalent(inner, form(y * z + w, (z,)))
    shadow = abstract(form(form(x, (x,)), (x,)))
    assert shadow is not abstract(form(form(x, (y,)), (x,)))
    assert instantiate(shadow, (z,)) is abstract(form(y, (y,)))


def test_supplied_expressions_remain_open_to_later_substitutions():
    f = form(x / y, (x, y))
    opened = instantiate(abstract(f), (y, x))
    assert opened is partial(f, {x: y, y: x})
    term = instantiate(abstract(f), (y * w, z))
    assert substitute(term, {y: z, z: x}) is (z * w) / x


def test_index_capture_with_different_extents():
    summed = index_sum(a[i] * w, (i,))
    s = abstract(summed)
    assert s is abstract(index_sum(a[j] * w, (j,)))
    result = substitute(s, {w: b[i]})
    assert result.expression.first is s.expression.first
    assert result.free_indices == ((i, 3),)
    assert alpha_equivalent(result, substitute_values(summed, {w: b[i]}))
    assert instantiate(result, (j,)) is a[j] * b[i]


def test_derivative_only_binds_its_expression():
    d = directional_derivative(x * w, x, x, z)
    s = abstract(d)
    assert (s.point, s.direction) == (x, z)
    out = substitute(s, {x: y, z: w, w: x})
    assert out.point is y and out.direction is w
    assert alpha_equivalent(out, directional_derivative(z * x, z, y, w))


def test_labels_are_opaque():
    tag = function(V, ("coefficient", x))
    assert instantiate(abstract(form(tag * x, (x,))), (y,)) is tag * y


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
def test_canonicalisation_is_idempotent(expression):
    term = abstract(expression)
    assert type(term) is type(expression)
    assert alpha_equivalent(term, expression)
    assert abstract(term) is term


def test_conjugation_is_part_of_the_signature():
    C = space("complex", None, scalar_type="complex")
    u = function(C, "u")
    f = form(u, (conjugate(u),))
    assert abstract(f) is not abstract(form(u, (u,)))
    assert alpha_equivalent(abstract(f), f)


def test_shared_expression_in_different_scopes():
    shared = x * y
    term = abstract(form(shared, (x,)) + form(shared, (y,)))
    first, second = term.first, term.second
    assert first.expression is not second.expression
    assert instantiate(first, (w,)) is w * y
    assert instantiate(second, (w,)) is x * w


def test_deep_shared_dag():
    expr = x
    for _ in range(1200):
        expr = expr + expr
    scope = abstract(form(expr, (x,)))
    result = instantiate(scope, (w,))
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
        abstract(s.expression)


def test_selector_identity_and_bound_identity_are_distinct():
    f = form(x * w, (x,))
    changed = substitute(abstract(f), {w: x})
    # A user-facing selector can still address the original slot.
    assigned = {x: y}
    values = tuple(assigned[name] for name in f.arguments)
    assert instantiate(changed, values) is y * x
    # The regular form API accepts the canonical form directly.
    assert changed.arguments != f.arguments
    assert partial(changed, {changed.arguments[0]: y}) is y * x


def test_merging_free_names_is_canonical():
    f = form(x * w + z, (x,))
    changed = substitute(abstract(f), {w: z})
    direct = abstract(form(x * z + z, (x,)))
    assert changed is direct
    assert instantiate(changed, (y,)) is y * z + z


def test_ordinary_subtrees_are_shared_inside_and_outside_a_binder():
    shared = (w + z) / y
    assert abstract(shared) is shared
    regular = x * shared
    closed = abstract(form(regular, (x,)))
    assert type(closed.expression) is type(regular) is Product
    assert closed.expression.second is shared
    assert shared in set(walk(closed))
    assert bottom_up(closed, lambda e: e) is closed
    assert instantiate(closed, (x,)) is regular


def test_a_shared_product_can_be_bound_in_one_operand_and_free_in_another():
    shared = x * w
    derivative = abstract(directional_derivative(shared, x, shared, z))
    assert derivative.point is shared
    assert derivative.expression is derivative.variable * w
    assert derivative.expression is not shared
    assert instantiate(derivative, (y,)) is y * w


def test_same_slot_number_in_nested_index_sums_keeps_both_extents():
    nested = index_sum(index_sum(a[i] * b[j], (j,)), (i,))
    closed = abstract(nested)
    (outer,) = closed.indices
    (inner,) = closed.expression.indices
    assert outer is not inner
    assert closed.expression.expression.free_indices == ((outer, 2), (inner, 3))
    assert closed.free_indices == ()
    assert alpha_equivalent(nested, closed)


def test_inserted_binders_get_levels_relative_to_the_insertion_site():
    summed = index_sum(a[i], (i,))
    closed = abstract(form(x * w, (x,)))
    inserted = substitute(closed, {w: abstract(summed)})
    assert inserted is abstract(form(x * summed, (x,)))
    assert instantiate(inserted, (w,)) is abstract(w * summed)


def test_ordinary_forms_share_canonical_storage_but_keep_named_selectors():
    f, g = form(x * w, (x,)), form(y * w, (y,))
    assert f.arguments == (x,) and g.arguments == (y,)
    assert f.canonical is g.canonical is f.canonical.canonical
    assert partial(f, {x: z}) is partial(g, {y: z}) is z * w
    assert w.canonical is w


def test_detached_body_preserves_outer_references():
    f = form(form(x * y, (y,)), (x,)).canonical
    (outer,) = f.arguments
    body = f.expression
    assert outer.canonical is outer
    assert body.canonical is body
    assert body.canonical is form(outer * z, (z,)).canonical
    assert occurs(outer, body.canonical)
    assert body.canonical is not form(z * z, (z,)).canonical


def test_curried_selectors_survive_successive_ordinary_calls():
    f = form(form(form(x * y * z, (z,)), (y,)), (x,))
    inner = partial(f, {x: w})
    assert inner is form(form(w * y * z, (z,)), (y,))
    last = partial(inner, {y: x})
    assert partial(last, {z: y}) is w * x * y
    captured = partial(f, {x: y})
    assert occurs(y, captured)
    assert captured.arguments != (y,)
    assert partial(partial(captured, {captured.arguments[0]: w}), {z: x}) is y * w * x


def test_partial_keeps_inserted_tensor_construction():
    supplied = index_sum(a[i], (i,))
    assert partial(form(x * x, (x,)), {x: supplied}) is supplied * supplied


def test_canonical_cache_releases_both_graphs():
    def references():
        coefficient = function(V, "canonical-lifetime")
        f = form(x * coefficient, (x,))
        return weakref.ref(f), weakref.ref(f.canonical), weakref.ref(coefficient)

    refs = references()
    gc.collect()
    assert all(ref() is None for ref in refs)


def test_forwarding_reuses_closed_inner_forms(monkeypatch):
    f = form(x * w, (x,))
    for _ in range(12):
        f = form(apply(f, (x,)), (x,))
    closed = f.canonical

    def unexpected_close(*args):
        pytest.fail("re-closed a form whose slots already identify its declarations")

    monkeypatch.setattr(locally_nameless, "_close", unexpected_close)
    for _ in range(12):
        call = partial(closed, {closed.arguments[0]: y})
        assert call.arguments == (y,)
        closed = call.form
    assert partial(closed, {closed.arguments[0]: y}) is y * w


def test_live_named_form_does_not_pin_a_second_graph(monkeypatch):
    f = form(x * function(V, "temporary-view"), (x,))
    graph = f.canonical
    ref, digest = weakref.ref(graph), graph.digest
    assert f.canonical is graph
    del graph
    gc.collect()
    assert ref() is None

    with monkeypatch.context() as patch:

        def unexpected_close(*args):
            pytest.fail("forgot the fingerprint after the canonical graph was released")

        patch.setattr(locally_nameless, "_close", unexpected_close)
        assert f.canonical_digest == digest

    assert f.canonical.digest == digest


def test_original_sibling_names_survive_sharing_one_canonical_binder():
    left, right = form(x * y, (y,)), form(x * z, (z,))
    f = form(left + right, (x, w))
    assert f.canonical.expression.first is f.canonical.expression.second
    assert (
        partial(f, {x: w * z, w: z}).canonical
        is (form(w * z * y, (y,)) + form(w * z * y, (y,))).canonical
    )
    staged = partial(f, {x: num(2)})
    assert staged.expression.first.arguments == (y,)
    assert staged.expression.second.arguments == (z,)


def test_derived_axes_cannot_merge_or_capture_an_inserted_index():
    d, e = index(("axis", x)), index(("axis", y))
    body = component_tensor(a[d] * b[e] * x, (d, e))
    f = form(body, (x, z))
    staged = partial(f, {x: y})
    p, q = staged.expression.indices
    assert p is not q
    assert staged.expression.expression is a[p] * b[q] * y
    inserted = partial(f, {x: a[e]})
    assert inserted.free_indices == ((e, 2),)
    assert e not in inserted.expression.indices


def test_a_shadowed_selector_does_not_change_its_derived_axis():
    axis = index(("axis", x))
    inner = form(index_sum(x * a[axis] * w, (axis,)), (x,))
    f = form(inner, (x, w))
    changed = partial(f, {x: y, w: z})
    assert changed is form(index_sum(x * a[axis] * z, (axis,)), (x,))


def test_derived_axis_tracks_compound_dependencies_but_keeps_opaque_labels():
    tag = function(V, ("coefficient", x))
    axis = index(("axis", (x + y, tag)))
    f = form(index_sum(a[axis] * x * tag, (axis,)), (x, y))
    changed = partial(f, {x: z})
    assert changed.expression.indices == (index(("axis", (z + y, tag))),)
    assert occurs(tag, changed)


def test_derived_label_respects_the_scope_of_an_embedded_form():
    axis = index(("axis", form(x, (x,))))
    f = form(index_sum(x * a[axis], (axis,)), (x, y))
    staged = partial(f, {x: num(2)})
    assert staged.expression.indices == (axis,)


def test_remaining_canonical_selectors_survive_a_gap_in_the_slot_numbers():
    f = form(x * y * z, (x, y, z)).canonical
    first, second, third = f.arguments
    pair = partial(f, {first: w})
    last = partial(pair, {second: x})
    assert last.arguments == (third,)
    assert partial(last, {third: y}) is w * x * y


def test_neither_form_api_needs_named_substitution_to_apply(monkeypatch):
    from uflx import scoped
    from uflx._src.binding import substitution

    def unexpected(*args, **kwargs):
        pytest.fail("application fell back to named substitution")

    monkeypatch.setattr(substitution, "_Substitution", unexpected)
    f = scoped.form(x * y * z, (x, y, z))
    staged = scoped.partial(f, {x: y})
    assert staged.arguments == (y, z)
    assert staged.free_functions == (y,)
    assert scoped.partial(staged, {y: x, z: w}) is y * x * w
    axis = index(("axis", x))
    g = form(form(index_sum(a[axis] * x * y, (axis,)), (y,)), (x,))
    inner = partial(g, {x: z})
    assert inner.arguments == (y,)
    assert inner.expression.indices == (index(("axis", z)),)
