# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Check canonical slots, positional application and graph sharing."""

import gc
import pickle
import weakref
from functools import Placeholder

import pytest

from uflx import types
from uflx._src.binding import analysis, locally_nameless
from uflx._src.binding.locally_nameless import Bound
from uflx._src.binding.scope import instantiate
from uflx.algorithms import bottom_up, walk
from uflx.arithmetic import conjugate, num
from uflx.binding import free_variables, occurs, open_scope, replace, value_substitution
from uflx.calculus import directional_derivative
from uflx.forms import apply, operator, variable
from uflx.nodes import Product
from uflx.passes import expand_applications
from uflx.spaces import euclidean_space
from uflx.tensors import component_tensor, index, index_sum, tensor, transpose

from .spaces import space

V = euclidean_space()
x, y, z, w = (variable(c, V) for c in "xyzw")
i, j = index("i"), index("j")
a = tensor((num(2), num(3)))
b = tensor((num(5), num(7), num(11)))


def test_interning_forgets_only_bound_names():
    s = operator(x * w, x)
    assert s is operator(y * w, y)
    slot = variable((Bound(0, 0),), V)
    assert s is operator(slot * w, slot)
    assert s.opened.body.second is w
    assert pickle.loads(pickle.dumps(s)) is s
    assert s is not operator(x * z, x)
    assert s.opened.body.first is not operator(x * z, x).opened.body.first
    assert operator(x, x, y) is not operator(x, y, x)
    assert operator(x, x, y) is not operator(x, (x, y))
    assert operator(x, x) is not operator(x, x, y)


def test_free_insertion_preserves_bound_occurrences():
    f = operator(x * w, x)
    result = value_substitution({w: x, x: z})(f)
    assert result.opened.body.first is result.opened.arguments[0]
    assert result.opened.body.second is x
    assert instantiate(result, (y,)) is y * x
    assert result is replace(f, {w: x})
    assert occurs(x, result)


def test_opening_nested_binders_preserves_the_outer_reference():
    s = operator(operator(x * y + w, y), x)
    outer = s.opened
    inner = outer.body.opened
    assert outer.arguments != inner.arguments
    assert inner.body is outer.arguments[0] * inner.arguments[0] + w
    inner = instantiate(s, (y,))
    assert inner is operator(y * x + w, x)
    assert instantiate(inner, (x,)) is y * x + w
    assert inner is operator(y * z + w, z)
    shadow = operator(operator(x, x), x)
    assert shadow is not operator(operator(x, y), x)
    assert instantiate(shadow, (z,)) is operator(y, y)


def test_supplied_expressions_remain_open_to_later_substitutions():
    f = operator(x / y, x, y)
    opened = instantiate(f, (y, x))
    assert opened is expand_applications(apply(f, y, x))
    term = instantiate(f, (y * w, z))
    assert value_substitution({y: z, z: x})(term) is (z * w) / x


def test_index_capture_with_different_extents():
    s = index_sum(a[i] * w, i)
    assert s is index_sum(a[j] * w, j)
    assert s.bound() == s.opened.indices
    result = value_substitution({w: b[i]})(s)
    assert result.opened.body.first is a[result.opened.indices[0]]
    assert result.free_indices == ((i, 3),)
    assert result is index_sum(a[j] * b[i], j)
    assert instantiate(result, (j,)) is a[j] * b[i]


def test_derivative_only_binds_its_expression():
    s = directional_derivative(x * w, x, z, at=x)
    assert (s.point, s.direction) == (x, z)
    out = value_substitution({x: y, z: w, w: x})(s)
    assert out.point is y and out.direction is w
    assert out is directional_derivative(z * x, z, w, at=y)


def test_only_structural_replacement_follows_a_name_inside_a_label():
    from uflx._src.binding.substitution import fill_slots

    coefficient = variable(("coefficient", y), V)
    f = operator(x * coefficient, x)
    # A name inside a label is absent from the cached free names of the form.
    assert not occurs(y, f)
    assert fill_slots(f, {y: z}) is f
    assert value_substitution({y: z})(f) is f
    assert replace(f, {y: z}) is operator(x * variable(("coefficient", z), V), x)


def test_cached_indices_do_not_hide_structural_replacements_in_labels():
    from uflx._src.binding.substitution import fill_slots

    coefficient = variable(("axis", i), V)
    assert analysis.analyse(coefficient).indices == frozenset()
    assert replace(coefficient, {i: j}) is variable(("axis", j), V)
    assert value_substitution({i: j})(coefficient) is coefficient
    assert fill_slots(coefficient, {i: j}) is coefficient


def test_height_preserving_substitution_scales_linearly(monkeypatch):
    from uflx._src.binding import substitution

    rewrite = substitution._rewrite_fields
    visits = 0

    def counted(*args):
        nonlocal visits
        visits += 1
        return rewrite(*args)

    monkeypatch.setattr(substitution, "_rewrite_fields", counted)

    def work(depth):
        arguments = [variable(("nested", k), V) for k in range(depth)]
        body, expected = x, z

        # Use every argument in the innermost body.
        for arg in arguments:
            body, expected = body * arg, expected * arg

        for arg in arguments:
            body, expected = operator(body, arg), operator(expected, arg)

        before = visits
        assert value_substitution({x: z})(body) is expected
        return visits - before

    small, large = work(8), work(16)
    assert 0 < small < large < 3 * small


def test_value_substitution_snapshots_mapping_and_reuses_shared_descendants(monkeypatch):
    from uflx._src.binding import substitution

    shared = x * y
    mapping = {x: z}
    at = value_substitution(mapping)
    mapping[x] = w
    visits = []
    rewrite = substitution._rewrite_fields

    def counted(node, *args):
        visits.append(node)
        return rewrite(node, *args)

    monkeypatch.setattr(substitution, "_rewrite_fields", counted)
    assert at(shared + x) is z * y + z
    assert at(shared / x) is (z * y) / z
    assert at(shared) is z * y
    assert visits.count(shared) == 1
    assert value_substitution(mapping)(shared) is w * y


def test_simultaneous_substitution_on_shared_operands():
    from uflx._src.binding.substitution import fill_slots

    shared = x / y
    root = shared + shared
    swapped = y / x

    assert value_substitution({x: y, y: x})(root) is swapped + swapped
    assert value_substitution({z: w})(root) is root

    for substitute in (replace, fill_slots):
        assert substitute(root, {x: y, y: x}) is swapped + swapped
        assert substitute(root, {z: w}) is root


def test_selecting_a_zero_component_removes_only_the_selected_index():
    from uflx.nodes import Zero

    zero = Zero((), ((i, 2), (j, 3)), (), "real")
    expected = Zero((), ((j, 3),), (), "real")
    assert instantiate(component_tensor(zero, i), (1,)) is expected
    assert value_substitution({i: 1})(zero) is expected
    assert replace(zero, {i: 1}) is expected


def test_labels_are_opaque():
    tag = variable(("coefficient", x), V)
    assert instantiate(operator(tag * x, x), (y,)) is tag * y


@pytest.mark.parametrize(
    "expression",
    [
        operator(x * y, (x, y)),
        operator(operator(x * y + w, y), x),
        operator(index_sum(a[i] * x, i), x),
        component_tensor(a[i], i, 3),
        directional_derivative(x * x, x, w, at=x),
        transpose(variable("A", euclidean_space(2, 3))),
    ],
)
def test_reconstruction_preserves_identity(expression):
    assert type(expression)(*expression.construction_arguments) is expression
    assert type(expression)(*expression.fresh_arguments()) is expression
    assert pickle.loads(pickle.dumps(expression)) is expression


def test_conjugation_is_part_of_the_signature():
    C = space("complex", None, scalar_type="complex")
    u = variable("u", C)
    f = operator(u, conjugate(u))
    assert f is not operator(u, u)
    assert f.bound() == (f.opened.body,)


def test_shared_expression_in_different_scopes():
    shared = x * y
    term = operator(shared, x) + operator(shared, y)
    first, second = term.first, term.second
    assert first.opened.body is not second.opened.body
    assert instantiate(first, (w,)) is w * y
    assert instantiate(second, (w,)) is x * w


def test_closure_shares_subexpressions_under_unrelated_binders(monkeypatch):
    close_fields = locally_nameless._close_fields
    visits = 0

    def counted(*args):
        nonlocal visits
        visits += 1
        return close_fields(*args)

    monkeypatch.setattr(locally_nameless, "_close_fields", counted)
    u, h = (variable(name, euclidean_space(2)) for name in ("u", "h"))

    def work(depth):
        root = variable(("shared", depth), V)
        body = root
        for _ in range(depth):
            # Two paths to the same body, with different local argument spaces.
            left = directional_derivative(body * x, x, y)
            right = directional_derivative(body * u[0], u, h)
            body = left + right

        before = visits
        operator(body, root)
        return visits - before

    # Keeping every outer binding would double the work at each level.
    small, large = work(5), work(8)
    assert 0 < small < large < 5 * small


def test_deep_shared_dag():
    expr = x
    for _ in range(1200):
        expr = expr + expr
    scope = operator(expr, x)
    result = instantiate(scope, (w,))
    for _ in range(1200):
        assert result.first is result.second
        result = result.first
    assert result is w


def test_slot_validation():
    s = operator(x, x)
    with pytest.raises(ValueError, match="one value"):
        instantiate(s, ())
    with pytest.raises(ValueError, match="shape"):
        instantiate(s, (a,))
    with pytest.raises(TypeError, match="integer array"):
        instantiate(index_sum(a[i], i), (x,))
    with pytest.raises(AttributeError):
        _ = s.expression


def test_slot_positions_are_independent_of_free_names():
    f = operator(x * w, x)
    changed = value_substitution({w: x})(f)
    assert instantiate(changed, (y,)) is y * x
    assert changed.argument_spaces == f.argument_spaces
    assert expand_applications(apply(changed, y)) is y * x


def test_merging_free_names_is_canonical():
    f = operator(x * w + z, x)
    changed = value_substitution({w: z})(f)
    direct = operator(x * z + z, x)
    assert changed is direct
    assert instantiate(changed, (y,)) is y * z + z


def test_ordinary_subtrees_are_shared_inside_and_outside_a_binder():
    shared = (w + z) / y
    regular = x * shared
    closed = operator(regular, x)
    assert type(closed.opened.body) is type(regular) is Product
    assert closed.opened.body.second is shared
    assert shared in set(walk(closed))
    assert bottom_up(closed, lambda e: e) is closed
    assert instantiate(closed, (x,)) is regular


def test_a_shared_product_can_be_bound_in_one_operand_and_free_in_another():
    shared = x * w
    derivative = directional_derivative(shared, x, z, at=shared)
    assert derivative.point is shared
    assert derivative.opened.body is derivative.opened.variable * w
    assert derivative.opened.body is not shared
    assert instantiate(derivative, (y,)) is y * w


def test_same_slot_number_in_nested_index_sums_keeps_both_extents():
    closed = index_sum(index_sum(a[i] * b[j], j), i)
    (outer,) = closed.opened.indices
    (inner,) = closed.opened.body.opened.indices
    assert outer is not inner
    assert closed.opened.body.opened.body.free_indices == ((outer, 2), (inner, 3))
    assert closed.free_indices == ()


def test_inserted_binders_preserve_inner_addresses():
    summed = index_sum(a[i], i)
    closed = operator(x * w, x)
    inserted = value_substitution({w: summed})(closed)
    assert inserted is operator(x * summed, x)
    assert instantiate(inserted, (w,)) is w * summed


def test_ordinary_forms_share_canonical_storage():
    f, g = operator(x * w, x), operator(y * w, y)
    assert f is g
    assert f.bound() == (f.opened.body.first,)
    assert expand_applications(apply(f, z)) is expand_applications(apply(g, z)) is z * w


def test_detached_body_preserves_outer_references():
    f = operator(operator(x * y, y), x)
    (outer,) = f.opened.arguments
    body = f.opened.body
    assert body is operator(outer * z, z)
    assert occurs(outer, body)
    assert body is not operator(z * z, z)


def test_binding_a_nested_form_requires_both_inherited_and_explicit_slots():
    nested = operator(operator(x * y, y), x)
    with pytest.raises(ValueError, match="one value per argument slot"):
        nested.bind_arguments((w,))

    with pytest.raises(ValueError, match="one value per argument slot"):
        nested.bind_arguments((w, y, z))


def test_curried_forms_use_inherited_slots_first():
    f = operator(operator(operator(x * y * z, z), y), x)
    inner = expand_applications(apply(f, Placeholder, Placeholder, w))
    assert inner is operator(operator(w * y * z, z), y)
    last = expand_applications(apply(inner, Placeholder, x))
    assert expand_applications(apply(last, y)) is w * x * y
    captured = expand_applications(apply(f, Placeholder, Placeholder, y))
    assert occurs(y, captured)
    assert captured.opened.arguments != (y,)
    assert (
        expand_applications(apply(expand_applications(apply(captured, Placeholder, w)), x))
        is y * w * x
    )


def test_partial_keeps_inserted_tensor_construction():
    supplied = index_sum(a[i], i)
    assert expand_applications(apply(operator(x * x, x), supplied)) is supplied * supplied


def test_binding_analysis_ignores_labels_and_removes_bound_indices():
    k = index("remaining")
    data = variable((index("opaque"),), euclidean_space(2, 3, 4))
    entry = data[i, j, k]
    assert analysis.cached_indices(entry) is None

    summed = index_sum(index_sum(entry, i), j)
    facts = analysis.analyse(summed)
    assert facts.height == 2
    assert facts.indices == {k}
    assert analysis.analyse(summed) is facts
    assert analysis.cached_indices(entry) == {i, j, k}


def test_missing_and_empty_binding_facts_are_distinct():
    u = variable("no-dependencies", V)
    assert analysis.cached_indices(u) is None
    assert analysis.height(u) == 0
    assert analysis.cached_indices(u) == frozenset()
    assert analysis.cached_free_names(u) is None
    assert analysis.cached_free_names(operator(u, u)) == frozenset()


def test_occurrence_cache_releases_targets():
    assert occurs(V, x)
    assert free_variables(x) == (x,)

    target = variable("temporary-query", V)
    ref = weakref.ref(target)
    assert not occurs(target, x)
    assert target not in free_variables(x)

    del target
    gc.collect()
    assert ref() is None


def test_canonical_cache_releases_form_and_coefficient():
    def references():
        coefficient = variable("canonical-lifetime", V)
        f = operator(x * coefficient, x)
        return weakref.ref(f), weakref.ref(coefficient)

    refs = references()
    gc.collect()
    assert all(ref() is None for ref in refs)


def test_forwarding_reuses_closed_inner_forms(monkeypatch):
    f = operator(x * w, x)
    for _ in range(12):
        f = operator(apply(f, x), x)

    def unexpected_close(*args):
        pytest.fail("re-closed a form whose slots already identify its declarations")

    monkeypatch.setattr(locally_nameless, "close", unexpected_close)
    for _ in range(12):
        call = instantiate(f, (y,))
        assert call.arguments == (y,)
        f = call.operator
    assert expand_applications(apply(f, y)) is y * w


def test_form_does_not_retain_source_names_or_reclose(monkeypatch):
    x = variable("temporary-view", V)
    ref = weakref.ref(x)
    f = operator(x * w, x)
    del x
    gc.collect()
    assert ref() is None

    def unexpected_close(*args):
        pytest.fail("re-closed a canonical form")

    monkeypatch.setattr(locally_nameless, "close", unexpected_close)
    assert expand_applications(apply(f, z)) is z * w


def test_siblings_differing_only_in_bound_names_share_the_result():
    left, right = operator(x * y, y), operator(x * z, z)
    f = operator(left + right, x, w)
    assert f.opened.body.first is f.opened.body.second
    assert expand_applications(apply(f, Placeholder, w * z, z)) is (
        operator(w * z * y, y) + operator(w * z * y, y)
    )
    staged = expand_applications(apply(f, Placeholder, num(2)))
    assert staged.opened.body.first is staged.opened.body.second
    assert expand_applications(apply(staged.opened.body.first, w)) is num(2) * w


def test_derived_axes_cannot_merge_or_capture_an_inserted_index():
    d, e = index(("axis", x)), index(("axis", y))
    body = component_tensor(a[d] * b[e] * x, d, e)
    f = operator(body, x, z)
    staged = expand_applications(apply(f, y))
    components = staged.opened.body.opened
    p, q = components.indices
    assert p is not q
    assert components.body is a[p] * b[q] * y
    inserted = expand_applications(apply(f, a[e]))
    assert inserted.free_indices == ((e, 2),)
    assert e not in inserted.opened.body.opened.indices


def test_a_shadowed_argument_does_not_change_its_derived_axis():
    axis = index(("axis", x))
    inner = operator(index_sum(x * a[axis] * w, axis), x)
    f = operator(inner, x, w)
    changed = expand_applications(apply(f, Placeholder, y, z))
    assert changed is operator(index_sum(x * a[axis] * z, axis), x)


def test_compound_axis_labels_disappear_and_free_labels_remain_opaque():
    tag = variable(("coefficient", x), V)
    axis = index(("axis", (x + y, tag)))
    f = operator(index_sum(a[axis] * x * tag, axis), x, y)
    changed = expand_applications(apply(f, z))
    assert changed is operator(index_sum(a[i] * z * tag, i), y)
    assert not occurs(x, changed)
    assert occurs(tag, changed)


def test_an_embedded_form_in_an_axis_label_is_never_rewritten():
    axis = index(("axis", operator(x, x)))
    f = operator(index_sum(x * a[axis], axis), x, y)
    staged = expand_applications(apply(f, num(2)))
    assert staged.opened.body.opened.indices != (axis,)
    assert staged is operator(index_sum(num(2) * a[i], i), y)


def test_remaining_positions_are_dense_after_each_partial_application():
    f = operator(x * y * z, x, y, z)
    pair = expand_applications(apply(f, w))
    last = expand_applications(apply(pair, x))
    assert len(last.opened.arguments) == 1
    assert expand_applications(apply(last, y)) is w * x * y


def test_application_needs_no_named_substitution(monkeypatch):
    from uflx.nodes import Base

    def unexpected(self):
        pytest.fail("application fell back to named substitution")

    monkeypatch.setattr(Base, "fresh_arguments", unexpected)
    f = operator(x * y * z, x, y, z)
    staged = instantiate(f, (y, (), ()))
    assert staged.argument_spaces == (V, V)
    assert staged.free_variables == (y,)
    assert instantiate(staged, (x, w)) is y * x * w
    axis = index(("axis", x))
    g = operator(operator(index_sum(a[axis] * x * y, axis), y), x)
    inner = instantiate(g, (z,))
    assert inner.argument_spaces == (V,)
    assert instantiate(inner, (w,)) is index_sum(a[i] * z * w, i)


def test_free_substitution_preserves_detached_slots_inside_an_expression():
    f = operator(x * w, x)
    detached = f.opened.arguments[0]
    mapping = {w: detached + y}
    for result in (value_substitution(mapping)(f), replace(f, mapping)):
        assert occurs(detached, result)
        assert expand_applications(apply(result, z)) is z * (detached + y)


def test_inserting_a_binder_restores_the_same_form_as_direct_construction():
    summed = index_sum(a[i], i)
    f = operator(x * w, x)
    expected = operator(x * summed, x)
    assert value_substitution({w: summed})(f) is expected
    assert replace(f, {w: summed}) is expected


def test_rebuilt_coefficient_label_cannot_capture_a_derivative_variable():
    u, v = (variable(("coefficient", k), V) for k in (x, y))
    d = directional_derivative(u * v, u, w, at=z)
    changed = replace(d, {y: x})
    assert occurs(u, changed)
    assert changed is directional_derivative(y * u, y, w, at=z)
    assert changed.opened.variable is not u


def test_derivative_and_index_factories_intern_alpha_equivalent_binders():
    d = directional_derivative(x * w, x, y, at=x)
    assert d is directional_derivative(z * w, z, y, at=x)
    assert (d.point, d.direction) == (x, y)
    assert d.opened.body is d.opened.variable * w
    for bind in (index_sum, component_tensor):
        assert bind(a[i], i) is bind(a[j], j)


def test_rebuilding_a_sum_after_adding_an_inner_sum_restores_canonical_slots():
    outer = index_sum(a[i] * w, i)
    inner = index_sum(b[j], j)
    rebuilt = bottom_up(outer, lambda node: inner if node is w else node)
    assert rebuilt is index_sum(a[i] * inner, i)
    assert rebuilt.opened.indices != inner.opened.indices


def test_a_detached_key_only_matches_outside_its_binder():
    derivative = directional_derivative(x * w, x, z, at=y)
    slot = derivative.opened.variable
    exposed = directional_derivative(x * w, x, slot, at=slot)
    expected = directional_derivative(x * w, x, y, at=y)
    assert replace(exposed, {slot: y}) is expected
    assert value_substitution({slot: y})(exposed) is expected
    assert replace(derivative, {slot * w: z}) is derivative
    assert value_substitution({slot * w: z})(derivative) is derivative


@pytest.mark.parametrize(
    "binder, record, close",
    [
        (
            operator(operator(x * y, y), x),
            types.OpenOperator,
            lambda body, args: operator(body, *args),
        ),
        (index_sum(a[i], i), types.OpenAxes, lambda body, axes: index_sum(body, *axes)),
        (
            component_tensor(a[i], i, 3),
            types.OpenAxes,
            lambda body, axes: component_tensor(body, *axes),
        ),
        (
            directional_derivative(x * w, x, y, at=x),
            types.OpenDerivative,
            lambda body, variable: directional_derivative(body, variable, y, at=x),
        ),
    ],
)
def test_openings_are_independent_and_reclosing_restores_identity(binder, record, close):
    from uflx._src.algorithms.traversal import walk_graph
    from uflx._src.nodes.structure import nodes_in

    stable = binder.opened
    first, second = open_scope(binder), open_scope(binder)
    assert binder.opened is stable
    assert len({stable.body, first.body, second.body}) == 3
    assert len({stable[1], first[1], second[1]}) == 3
    for view in (stable, first, second):
        assert isinstance(view, record)
        assert close(*view) is binder
    assert binder.construction_arguments[:2] == stable
    assert stable.body in set(walk(binder))
    assert not any(
        isinstance(n, Bound)
        for n in walk_graph((binder,), lambda n: nodes_in(n, n.construction_fields))
    )
    assert pickle.loads(pickle.dumps(binder)) is binder


def test_canonical_inspection_reads_stored_slots_without_opening(monkeypatch):
    from uflx._src.binding import scope
    from uflx._src.nodes import base

    matrix = component_tensor(index_sum(a[i] * b[j], j), i, 4)
    f = operator(x * y, (x, y))
    d = directional_derivative(x * y, x, z, at=w)

    def unexpected(*args, **kwargs):
        pytest.fail("canonical inspection opened a scope or constructed a node")

    monkeypatch.setattr(scope, "open_fields", unexpected)
    monkeypatch.setattr(base, "_digest_of", unexpected)
    outer = matrix.canonical
    assert outer is matrix.canonical
    (row,) = outer.indices
    assert outer.axes == ((row, 2), ((), 4))
    product, ((column, _),) = outer.body.canonical
    assert product.first.indices == (row,)
    assert product.second.indices == (column,)
    assert row is not column
    body, ((u, v),) = f.canonical
    assert body.first is u and body.second is v
    assert d.canonical.body.first is d.canonical.variable
    assert d.point is w and d.direction is z


def test_bound_functions_follow_declaration_order_across_groups():
    f = operator(x * y, (y, x), z)
    (first, second), third = f.opened.arguments
    assert f.bound() == (first, second, third)


def test_canonical_slots_can_be_shared_but_opened_names_are_distinct():
    left, right = operator(x * w, x), operator(x * z, x)
    assert left.canonical.arguments == right.canonical.arguments
    assert left.opened.arguments != right.opened.arguments
    assert left.canonical.arguments != left.opened.arguments


def test_open_component_tensor_keeps_repetition_axes_in_place():
    repeated = component_tensor(a[i], 3, i, 4)
    assert repeated.bound() == repeated.opened.indices

    view = open_scope(repeated)
    (k,) = view.indices
    assert view.body is a[k]
    assert view.axes == (((), 3), (k, 2), ((), 4))
    assert component_tensor(view.body, *view.axes) is repeated
    assert repeated.value_shape == (3, 2, 4)


def test_open_derivative_leaves_external_arguments_alone():
    variation = directional_derivative(x * y, (x, y), (y, x), at=(x, y))
    assert variation.bound() == variation.opened.variable

    opened = open_scope(variation)
    assert opened.body is opened.variable[0] * opened.variable[1]
    assert variation.point == (x, y)
    assert variation.direction == (y, x)
    assert directional_derivative(*opened, variation.direction, at=variation.point) is variation


def test_partial_does_not_capture_a_detached_remaining_slot():
    f = operator(x * y, x, y)
    detached = f.opened.arguments[1]
    staged = expand_applications(apply(f, detached))
    assert occurs(detached, staged)
    assert expand_applications(apply(staged, z)) is detached * z
    with pytest.raises(TypeError, match="Placeholder"):
        expand_applications(apply(f, None))


def test_tensor_selection_avoids_a_colliding_inner_index():
    loose = index_sum(a[i], i).opened.indices[0]
    rows = component_tensor(index_sum(a[i] * b[j], j), i)
    assert instantiate(rows, (loose,)) is index_sum(a[loose] * b[j], j)
    assert instantiate(rows, (1,)) is index_sum(a[1] * b[j], j)
    with pytest.raises(IndexError):
        instantiate(rows, (2,))


def test_full_application_and_tensor_selection_do_not_open_unrelated_scopes(monkeypatch):
    from uflx._src.binding import scope

    def unexpected(*args):
        pytest.fail("supplying closed values should fill the stored body directly")

    monkeypatch.setattr(scope, "open_fields", unexpected)
    assert instantiate(operator(x * w, x), (y,)) is y * w
    assert instantiate(component_tensor(a[i] * w, i), (0,)) is a[0] * w


def test_derivative_replay_reuses_a_fresh_inner_binder(monkeypatch):
    from uflx._src.binding import scope
    from uflx.passes import apply_derivatives

    # The direction has a free index of a different extent from the sum.
    loose = index_sum(b[j], j).opened.indices[0]
    variation = directional_derivative(index_sum(a[i] * x, i), x, b[loose], at=z)
    openings = []

    original = scope.open_fields

    def counted(node):
        if node is not variation:
            openings.append(node)
        return original(node)

    with monkeypatch.context() as patch:
        patch.setattr(scope, "open_fields", counted)
        result = apply_derivatives(variation)
    assert openings and len(openings) == len(set(openings))
    assert result.free_indices == ((loose, 3),)
    assert apply_derivatives(variation) is result


def test_positional_patterns_cannot_expose_slots():
    from uflx.nodes import ComponentTensor, DirectionalDerivative, IndexSum, Operator

    for binder in (
        operator(x * y, x),
        index_sum(a[i], i),
        component_tensor(a[i], i),
        directional_derivative(x * w, x, y, at=x),
    ):
        match binder:
            case (
                Operator(_, _)
                | IndexSum(_, _)
                | ComponentTensor(_, _)
                | DirectionalDerivative(_, _)
            ):
                pytest.fail("the closed binder exposed a body through a positional pattern")


def test_rewrites_do_not_capture_a_name_saved_during_inspection():
    from uflx.algorithms import rewrite

    f = operator(x * w, x)
    (v,) = f.opened.arguments
    for transform in (bottom_up, rewrite):
        result = transform(f, lambda node: v if node is w else node)
        assert occurs(v, result)
        assert expand_applications(apply(result, z)) is z * v


def test_full_application_renumbers_nested_binders_below_an_ordinary_operation():
    supplied = index_sum(a[i], i)
    f = operator(index_sum(x * b[j], j) + z, x)
    assert expand_applications(apply(f, supplied)) is index_sum(supplied * b[j], j) + z


def test_pickled_openings_from_independent_processes_cannot_capture_each_other():
    import subprocess
    import sys

    code = """
import pickle
import sys
from uflx.binding import open_scope
from functools import Placeholder
from uflx.forms import operator, variable
from functools import Placeholder
from uflx.spaces import euclidean_space

x = variable("x", euclidean_space())
view = open_scope(operator(x, x))
pickle.dump(view.arguments[0], sys.stdout.buffer)
"""
    first, second = (
        pickle.loads(subprocess.check_output([sys.executable, "-c", code])) for _ in range(2)
    )
    assert first is not second
    assert expand_applications(apply(operator(first * second, first), z)) is z * second


@pytest.mark.parametrize("bind", [index_sum, component_tensor])
def test_selecting_and_renaming_indices_avoids_capture(bind):
    expr = bind(a[i] * b[j], i)
    (saved,) = expr.opened.indices
    # The saved name is both a free source and a replacement under its own binder.
    outer = expr * a[saved]
    expected = bind(a[i] * b[saved], i) * a[0]
    mapping = {saved: 0, j: saved}
    assert replace(outer, mapping) is expected
    assert value_substitution(mapping)(outer) is expected


@pytest.mark.parametrize("bind", [index_sum, component_tensor])
def test_value_substitution_keeps_index_scopes_closed(monkeypatch, bind):
    from uflx._src.binding import scope

    k = index("k")
    expr = bind(a[i] * b[j], i)
    expected = bind(a[i] * b[k], i)
    selected = bind(a[i] * b[1], i)

    def unexpected(*args):
        pytest.fail("index selection and renaming should preserve the bound slots")

    monkeypatch.setattr(scope, "open_fields", unexpected)
    monkeypatch.setattr(locally_nameless, "close", unexpected)
    assert value_substitution({j: k})(expr) is expected
    assert value_substitution({j: 1})(expr) is selected


@pytest.mark.parametrize("bind", [index_sum, component_tensor])
def test_selecting_a_saved_index_changes_only_free_uses(bind):
    expr = bind(a[i] * b[j], i)
    (saved,) = expr.opened.indices
    # The same index may be free elsewhere in the graph being transformed.
    outer = expr * a[saved]
    expected = bind(a[i] * b[1], i) * a[0]
    mapping = {saved: 0, j: 1}
    assert replace(outer, mapping) is expected
    assert value_substitution(mapping)(outer) is expected


def test_local_algebra_preserves_free_indices():
    from uflx.optimisation import optimise, reduce_tensors, simplify

    v = variable("local-algebra", euclidean_space(2))
    expr = index_sum((v[i] * num(1)) * b[j], i)
    expected = index_sum(v[i] * b[j], i)
    hoisted = b[j] * index_sum(v[i], i)

    assert simplify(expr) is expected
    assert optimise(expr) is hoisted
    assert reduce_tensors(expr) is expr


def test_reconstructed_slice_does_not_capture_outer_index():
    from uflx.optimisation import optimise, reduce_tensors, simplify

    # Both axes have extent two, so accidental capture would pass validation.
    matrix = variable("matrix", euclidean_space(2, 2))
    row = tensor((matrix[i, 0], matrix[i, 1]))
    expr = index_sum(row, i)
    expected = index_sum(matrix[i], i)

    for rewrite in (reduce_tensors, simplify, optimise):
        assert rewrite(expr) is expected


def test_contracting_first_axis_renumbers_remaining_slot():
    from uflx.optimisation import simplify
    from uflx.tensors import identity

    v = variable("vector", euclidean_space(2))
    total = index_sum(identity(2)[i, j] * v[i], i, j)
    assert simplify(total) is index_sum(v[j], j)


def test_removing_inner_scope_lowers_outer_slot():
    from uflx.optimisation import simplify

    v = variable("vector", euclidean_space(2))
    inner = component_tensor(v[i] * b[j], j)
    assert simplify(index_sum(inner[0], i)) is index_sum(v[i] * num(5), i)


def test_repetition_without_bound_axes_still_repairs_inner_scopes():
    v = variable("repeated", euclidean_space(3))
    repeated = component_tensor(index_sum(v[i] * w, i), 3)
    value = index_sum(v[i], i)
    actual = instantiate(operator(repeated, w), (value,))
    assert actual is component_tensor(index_sum(v[i] * value, i), 3)
