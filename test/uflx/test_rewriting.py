# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Replacement processing and recipe termination."""

from unittest.mock import patch

import pytest

from uflx._src.algorithms.reconstruction import map_construction, rebuild_fields
from uflx._src.algorithms.rewriting import value_rewriter
from uflx._src.algorithms.scheduler import resolve_requests
from uflx._src.algorithms.traversal import tensor_requests
from uflx._src.binding import locally_nameless
from uflx._src.binding.scope import instantiate
from uflx._src.passes import derivatives
from uflx.algorithms import analyse, bottom_up, rewrite, top_down, walk
from uflx.arithmetic import num
from uflx.binding import replace
from uflx.calculus import directional_derivative, gradient
from uflx.extension import value
from uflx.forms import apply, operator, variable
from uflx.nodes import AbstractExpression, Tensor, Zero
from uflx.passes import apply_gradients, lower
from uflx.spaces import euclidean_space
from uflx.tensors import tensor

from .spaces import space


def test_deep_form_preserves_shape_domain_and_inherited_slot():
    domain = euclidean_space(2)
    V = space("deep-form", domain, value_shape=(2,), scalar_type="real")
    x, y = variable("x", V), variable("y", V)
    f = operator(x, x)
    for _ in range(1200):
        f = operator(f)
    assert f.value_shape == (2,)
    assert f.domain is domain
    assert lower(apply(f, y)) is y


def test_mapping_nested_operands_reuses_unchanged_tuples():
    a, b = num(1), num(2)
    shared = (a, a)
    arguments = (shared, (b, shared))
    assert map_construction(arguments, lambda node: node) is arguments

    visits = []

    def replace(node):
        visits.append(node)
        return a if node is b else node

    result = map_construction(arguments, replace)
    assert result == (shared, (a, shared))
    assert result[0] is result[1][1] is shared
    assert visits == [a, a, b, a, a]


def test_deep_shared_graph_lowering_and_scoped_replacement():
    V = space("deep", None, scalar_type="real")
    x, y = variable("x", V), variable("y", V)
    original, expected = x, y
    for _ in range(1000):
        original = original / original - original
        expected = expected / expected - expected
    assert lower(original) is original
    assert bottom_up(original, lambda e: y if e is x else e) is expected
    assert replace(original, {x: y}) is expected

    replaced = replace(operator(original + y, y), {x: y})
    (fresh,) = replaced.opened.arguments
    assert fresh is not y
    assert replaced.opened.body is expected + fresh


def test_partial_reuses_shared_body_across_unrelated_binders():
    V = space("shared", None, scalar_type="real")
    x, v = variable("x", V), variable("v", V)
    slots = tuple(variable(name, V) for name in "abcd")
    fresh_slots = tuple(variable(name, V) for name in "ABCD")

    def nest(body, slots):
        for u in slots:
            body = operator(body * u, u) + operator(body * v, v)
        return body

    shared = x * x
    outer = operator(nest(shared, slots), x, *slots)
    # Substituting x = a+b+c+d must leave all four names free.
    a, b, c, d = slots
    value = a + b + c + d
    expected = nest(value * value, fresh_slots)
    one = num(1)
    with patch.object(
        locally_nameless, "rebuild_fields", wraps=locally_nameless.rebuild_fields
    ) as rebuild_node:
        result = instantiate(outer, (value, one, one, one, one))

    assert result is expected
    # Binding has already replaced x*x. All paths share the substituted body.
    assert rebuild_node.call_count == 0
    assert sum(node is value * value for node in walk(result)) == 1


@pytest.mark.parametrize("spatial", [False, True], ids=["directional", "gradient"])
def test_lower_derivative_of_deep_sum_preserves_grouping(spatial):
    domain = euclidean_space(2)
    V = space("deep-sum", domain, scalar_type="real")
    w, h = variable("w", V), variable("h", V)
    expression = w
    for _ in range(1200):
        expression = expression + w

    if spatial:
        result = lower(gradient(expression, domain))
        (axis,) = result.opened.indices
        term = gradient(w, domain)[axis]
        result = result.opened.body
    else:
        result = lower(directional_derivative(expression, w, h))
        term = h

    expected = term
    for _ in range(1200):
        expected = expected + term
    assert result is expected


def test_deep_replacement_chain_is_resolved_in_order():
    visited = []

    def rule(e):
        visited.append(e.value)
        return num(e.value + 1) if e.value < 1500 else e

    assert rewrite(num(0), rule) is num(1500)
    assert visited == list(range(1501))


def test_mapping_deep_tuple_keeps_unchanged_branches():
    a, b = num(1), num(2)
    data = a
    for _ in range(1500):
        data = (data,)
    assert map_construction(data, lambda e: e) is data
    result = map_construction(data, lambda e: b)
    for _ in range(1500):
        (result,) = result
    assert result is b


def test_replacement_operands_are_processed_and_shared_nodes_reused():
    calls = []

    def rule(e):
        calls.append(e)
        return num(2) if e == num(1) else e

    out = rewrite(tensor((num(1), num(1))), rule)
    assert out == tensor((num(2), num(2)))
    assert calls.count(num(1)) == calls.count(num(2)) == 1
    assert rebuild_fields(out, {out.field_named("entries"): out.entries}) is out


def test_fixed_and_dynamic_visits_on_shared_branches():
    a, b, c, d = map(num, (1, 2, 3, 4))
    shared, later = a + b, c + a
    root = tensor((shared, later, a, shared))
    calls = []

    def rule(node):
        calls.append(node)
        return {b: later, c: d}.get(node, node)

    # A fixed pass uses the replacement as supplied, even if it is a later sibling.
    fixed = tensor((a + later, d + a, a, a + later))
    assert bottom_up(root, rule) is fixed
    assert calls == [a, b, a + later, c, d + a, fixed]

    # A dynamic pass finishes that sibling immediately and reuses its result.
    resolved = a + (d + a)
    dynamic = tensor((resolved, d + a, a, resolved))
    calls.clear()
    assert rewrite(root, rule) is dynamic
    assert calls == [a, b, c, d, d + a, resolved, dynamic]


def test_replacement_cannot_request_an_original_ancestor():
    a, b = num(1), num(2)
    root = a + b
    with pytest.raises(ValueError, match="rewrite cycle") as exc:
        rewrite(root, lambda node: root if node is b else node)
    assert exc.value.args[1] is root


def test_replacement_cycles_raise():
    with pytest.raises(ValueError, match="rewrite cycle"):
        rewrite(num(1), lambda e: num(2) if e == num(1) else num(1))


def test_nested_rewrite_request_detects_an_active_ancestor():
    a = num(1)
    parent = a + num(2)
    expand = value_rewriter(lambda node: expand(parent) if node is a else node)
    with pytest.raises(ValueError, match="rewrite cycle") as exc:
        expand(parent)
    assert exc.value.args[1] is parent


def test_failed_rewrite_can_retry_the_same_root():
    leaf = num(1)
    root = leaf + leaf
    attempts = 0

    def rule(node):
        nonlocal attempts
        if node is leaf:
            attempts += 1
            if attempts == 1:
                raise RuntimeError("interrupted")
        return node

    expand = value_rewriter(rule)
    with pytest.raises(RuntimeError, match="interrupted"):
        expand(root)
    assert expand(root) is root
    assert attempts == 2


def test_retained_gradient_is_not_reconstructed_on_each_visit():
    P = euclidean_space(2)
    u = variable("u", space("field", P, value_shape=(2,)))
    for e in (gradient(u, P), gradient(gradient(u, P), P)):
        assert apply_gradients(e) is e
        assert rewrite(e, lambda n: n) is e


def test_spatial_gradient_preserves_operator_arguments():
    P = euclidean_space(2)
    V = space("field", P, scalar_type="real")
    u, v = variable("u", V), variable("v", V)
    f = operator(u * v, (u, v))
    expected = operator(apply_gradients(gradient(u * v)), (u, v))
    assert apply_gradients(gradient(f)) is expected
    assert lower(gradient(f)) is lower(expected)


def test_spatial_lowering_follows_alternating_extension_and_derivative_rules():
    x = variable("x", euclidean_space())

    class Stage(AbstractExpression):
        identifier = "test.Stage"
        is_pointwise = False
        value_shape = free_indices = argument_spaces = ()
        domain = None
        scalar_type = "real"
        steps: int

        def expand_in_gradients(self):
            if self.steps == 0:
                return num(3)

            return directional_derivative(Law(x, self.steps), x, num(1))

    class Law(AbstractExpression):
        identifier = "test.Law"
        is_pointwise = False
        value_shape = free_indices = argument_spaces = ()
        domain = None
        scalar_type = "real"
        operand: AbstractExpression = value()
        steps: int

        def forward_derivative(self, at, d, depends):
            return Stage(self.steps - 1)

    assert lower(Stage(12)) is num(3)


def test_spatial_extension_cycle_through_derivative():
    x = variable("x", euclidean_space())

    class RecursiveField(AbstractExpression):
        identifier = "test.RecursiveField"
        is_pointwise = False
        value_shape = free_indices = argument_spaces = ()
        domain = None
        scalar_type = "real"

        def expand_in_gradients(self):
            return directional_derivative(x, x, self)

    with pytest.raises(ValueError, match="rewrite cycle"):
        lower(RecursiveField())


def test_spatial_extension_growth_without_a_cycle():
    class GrowingField(AbstractExpression):
        identifier = "test.GrowingField"
        is_pointwise = False
        value_shape = free_indices = argument_spaces = ()
        domain = None
        scalar_type = "real"
        step: int

        def expand_in_gradients(self):
            return GrowingField(self.step + 1)

    with pytest.raises(ValueError, match="spatial extension expansion limit exceeded"):
        lower(GrowingField(0))


def test_derivative_of_wide_tensor_replays_once(monkeypatch):
    V = space("wide", None, scalar_type="real")
    x, h = variable("x", V), variable("h", V)
    entries = (x, *(variable(str(i), V) for i in range(63)))
    wide = tensor(entries)
    variation = directional_derivative(wide, x, h)
    starts = 0
    original = derivatives.derivative_of_node

    def counted(node, *args):
        nonlocal starts
        # Opening a scope can give the differentiated variable a fresh name.
        if isinstance(node, Tensor) and node.entries[1:] == entries[1:]:
            starts += 1
        return original(node, *args)

    monkeypatch.setattr(derivatives, "derivative_of_node", counted)
    result = derivatives.apply_derivatives(variation)
    assert starts == 2  # First missing child, then one pass over the resolved entries.
    assert result.entries[0] is h
    assert all(isinstance(e, Zero) for e in result.entries[1:])


def test_tensor_requests_keep_context_and_skip_independent_branches():
    a, b = num(1), num(2)
    row = tensor((a, b, a))
    matrix = tensor((row, row))
    leaves = []

    def rule(read, node, scale):
        if scale == 0:
            return 0
        if isinstance(node, Tensor):
            return sum(read(child, scale) for child in node.entries)
        leaves.append((node, scale))
        return scale * node.value

    evaluate = resolve_requests(rule, batch=tensor_requests)
    assert evaluate(matrix, 0) == 0
    assert leaves == []
    assert evaluate(matrix, 2) == 16
    assert evaluate(matrix, 3) == 24
    assert leaves == [(a, 2), (b, 2), (a, 3), (b, 3)]


def test_request_batch_propagates_cycles_and_errors():
    def rule(read, key):
        if key == "start":
            return read("leaf") + read("start")
        if key == "invalid":
            raise TypeError("invalid input")
        return 1

    def batch(key):
        if key == "start":
            yield ("leaf",)
            yield ("start",)

    evaluate = resolve_requests(rule, batch=batch)
    with pytest.raises(ValueError, match="rewrite cycle"):
        evaluate("start")
    with pytest.raises(TypeError, match="invalid input"):
        evaluate("invalid")
    assert evaluate("leaf") == 1


def test_walk_and_analyse_share_nodes_but_keep_operand_positions():
    a, b = num(1), num(2)
    row = tensor((b, a, b))
    root = tensor((row, row))
    assert list(walk(root)) == [root, row, b, a]
    calls = []

    def collect(node, children):
        calls.append(node)
        return children if children else node.value

    results = analyse(root, collect)
    assert results == {a: 1, b: 2, row: (2, 1, 2), root: ((2, 1, 2), (2, 1, 2))}
    assert calls == [b, a, row, root]


def test_walk_and_analyse_are_stack_safe():
    root = num(1)
    for _ in range(1500):
        root = root + root
    assert sum(1 for _ in walk(root)) == 1501
    depths = analyse(root, lambda _, children: 1 + max(children, default=0))
    assert depths[root] == 1501


def test_fixed_passes_finish_shared_operands_before_either_parent():
    a, b, c = map(num, (1, 2, 3))
    shared = a + b
    left, right = shared * c, c + shared
    root = tensor((left, right, shared))
    expected = [a, b, shared, c, left, right, root]
    assert list(analyse(root, lambda node, children: None)) == expected

    visits = []

    def identity(node):
        visits.append(node)
        return node

    assert bottom_up(root, identity) is root
    assert visits == expected


def test_rewrite_checks_replacement_shape_while_bottom_up_accepts_it():
    x = num(1)
    vector = tensor((x, x))
    assert bottom_up(x, lambda _: vector) is vector
    with pytest.raises(ValueError, match="matching shapes"):
        rewrite(x, lambda _: vector)


def test_walk_and_analyse_follow_values_and_skip_unused_declarations():
    V = space("unused", None, scalar_type="real")
    x, y = variable("x", V), variable("y", V)
    root = operator(x, y)
    assert list(walk(root)) == [root, x]
    assert analyse(root, lambda _, children: len(children)) == {x: 0, root: 1}


def test_analyse_keeps_results_local_to_each_call():
    x = num(1)
    root = x + x
    results = analyse(root, lambda _, children: sum(children) if children else 1)
    results[x] = 100
    assert analyse(root, lambda _, children: sum(children) if children else 2) == {x: 2, root: 4}


def test_field_direction_through_deep_forms():
    x = variable("x", euclidean_space())
    h = variable("h", space("field", euclidean_space(2), scalar_type="real"))
    body, expected = x, h

    for _ in range(1200):
        body, expected = operator(body), operator(expected)

    assert derivatives.apply_derivatives(directional_derivative(body, x, h)) == expected


def test_top_down_prunes_and_reuses_shared_replacements():
    a, b = num(1), num(2)
    kept = a * a
    root = kept + (b + b)
    seen = []

    def replace(node):
        seen.append(node)
        if node is kept:
            return node

        if node is b:
            return a + b

        return None

    assert top_down(root, replace) is kept + ((a + b) + (a + b))
    assert seen == [root, kept, b + b, b]


def test_lowering_inactive_passes_leave_binders_closed():
    x = variable("x", euclidean_space())
    expression = operator(x * x, x)

    with patch.object(type(expression), "fresh_arguments", side_effect=AssertionError):
        assert lower(expression) is expression


def test_conditional_requests_survive_rule_exception_handlers():
    def rule(read, key):
        if key == 0:
            return 0

        try:
            previous = read(key - 1)
        except Exception:
            return -1

        return previous + 1 if previous >= 0 else read(key)

    assert resolve_requests(rule)(1200) == 1200


def test_spatial_lowering_resolves_derivatives_introduced_by_gradient_expansion():
    x = variable("x", euclidean_space())

    class TangentField(AbstractExpression):
        identifier = "test.TangentField"
        is_pointwise = False
        value_shape = free_indices = argument_spaces = ()
        domain = None
        scalar_type = "real"

        def expand_in_gradients(self):
            return directional_derivative(x, x, num(3))

    assert apply_gradients(TangentField()) is directional_derivative(x, x, num(3))
    assert lower(TangentField()) is num(3)
