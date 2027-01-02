# SPDX-License-Identifier: MIT
"""Linear combinations of sums and independent argument slots."""

import pytest

from uflx._src import linearity
from uflx.analysis import check_multilinear, extract_blocks, group_reductions
from uflx.arithmetic import conditional, conjugate, less_than, num, zero
from uflx.calculus import directional_derivative
from uflx.forms import apply, operator, variable
from uflx.optimisation import (
    optimise,
    simplify,
)
from uflx.passes import apply_derivatives
from uflx.spaces import dual_space, euclidean_space, tensor_product_space
from uflx.tensors import component_tensor, determinant, index, index_sum, tensor


def test_nonlinear_parameter_before_tensor_extraction():
    x, y = (variable(name, euclidean_space(2)) for name in "xy")
    k = variable("k", euclidean_space())
    square = operator(k * k, k)
    a = operator(apply(square, k) * (x @ y), k, x, y)

    with pytest.raises(ValueError, match="multilinearity"):
        extract_blocks(a)

    c = variable("c", euclidean_space())
    supplied = apply(a, c)
    check_multilinear(supplied)
    expected = operator(c * c * (x @ y), x, y)
    assert extract_blocks(supplied) == extract_blocks(expected)

    # Expanding an application inside an explicit form keeps its original block keys.
    nested = operator(apply(square, c) * (x @ y), x, y)
    assert extract_blocks(nested)[nested.bound()] == extract_blocks(expected)[expected.bound()]


def test_dual_pairing_groups_mixed_components():
    V = euclidean_space()
    u, v, p = (variable(name, V) for name in "uvp")
    op = variable("op", dual_space((V, V)))
    pair = apply(op, (u, p))
    check_multilinear(operator(pair, op, (u, p)))

    with pytest.raises(ValueError, match="multilinearity"):
        check_multilinear(operator(pair, op, u, p))

    # Distinct dual factors each take one independent argument.
    B = variable("B", tensor_product_space(dual_space(V), dual_space(V)))
    check_multilinear(operator(apply(B, u, v), B, u, v))
    with pytest.raises(ValueError, match="multilinearity"):
        check_multilinear(operator(apply(B, u, u), u))


def test_mixed_slot():
    u, p, v = (variable(name, euclidean_space()) for name in "upv")
    check_multilinear(operator(u * v + p * v, (u, p), v))
    with pytest.raises(ValueError, match="multilinearity"):
        check_multilinear(operator(u * p, (u, p)))

    with pytest.raises(ValueError, match="Unused"):
        check_multilinear(operator(u, u, v))


def test_nested_blocks():
    v, u = (variable(name, euclidean_space(2)) for name in "vu")
    p = variable("p", euclidean_space(3))
    r = variable("r", euclidean_space())
    a = operator(tensor((v @ u, r * u[0])), ((v, p), r), u)
    v, p, r, u = a.bound()
    blocks = extract_blocks(a)
    assert list(blocks) == [(v, u), (p, u), (r, u)]
    assert blocks[v, u].value_shape == (2, 2, 2)
    assert blocks[p, u] == zero((3, 2, 2), (), (), "real")
    assert blocks[r, u].value_shape == (2, 2)
    assert simplify(blocks[r, u][0, 1]) == num(1)


def test_successive_mixed_projections():
    x, y = (variable(name, euclidean_space(2)) for name in "xy")
    u, v = (variable(name, euclidean_space(3)) for name in "uv")
    p, q = (variable(name, euclidean_space()) for name in "pq")
    form = operator((x @ y) * p + (u @ v) * q, (x, u), (y, v), (p, q))

    blocks = extract_blocks(form)
    x, u, y, v, p, q = form.bound()
    assert list(blocks) == [(a, b, c) for a in (x, u) for b in (y, v) for c in (p, q)]

    for key, block in blocks.items():
        a, b, _ = key
        if key in ((x, y, p), (u, v, q)):
            (expected,) = extract_blocks(operator(a @ b, a, b)).values()
            assert block == expected
        else:
            assert block == zero(a.value_shape + b.value_shape, (), (), "real")


def test_zero_mixed_projections_preserve_result_axes():
    x, y = (variable(name, euclidean_space(2)) for name in "xy")
    p, q = (variable(name, euclidean_space()) for name in "pq")
    form = operator(num(0) * (x @ y) * x, (x, p), (y, q))
    x, p, y, q = form.bound()
    blocks = extract_blocks(form)

    assert list(blocks) == [(x, y), (x, q), (p, y), (p, q)]
    for (a, b), block in blocks.items():
        assert block == zero(a.value_shape + b.value_shape + (2,), (), (), "real")


def test_scalar_form_preserves_literal_zero():
    assert extract_blocks(operator(num(0))) == {(): num(0)}


def test_zero_branch():
    u, k = (variable(name, euclidean_space()) for name in "uk")
    predicate = less_than(k, num(0))
    check_multilinear(operator(conditional(predicate, u, num(0)), u))

    with pytest.raises(ValueError, match="multilinearity"):
        check_multilinear(operator(conditional(predicate, u, num(1)), u))

    with pytest.raises(ValueError, match="Nonlinear"):
        check_multilinear(operator(conditional(less_than(u, num(0)), u, num(0)), u))


def test_check_selected_tensor_entry():
    u, v = (variable(name, euclidean_space()) for name in "uv")
    entries = tensor((u, v, u * u))
    check_multilinear(operator(entries[0], u))

    with pytest.raises(ValueError, match="Unused"):
        check_multilinear(operator(entries[1], u))

    with pytest.raises(ValueError, match="multilinearity"):
        check_multilinear(operator(entries[2], u))

    with pytest.raises(ValueError, match="multilinearity"):
        check_multilinear(operator(entries[index("i")], u))


def test_zero_factor_is_independent_of_product_order():
    u = variable("u", euclidean_space())
    z = zero((), (), (), "real")
    for value in (num(0) * (u * u), (u * u) * num(0)):
        check_multilinear(operator(value, u))
        assert simplify(value) is z

    undefined = num(0) / num(0)
    assert simplify(undefined) is undefined
    with pytest.raises(ValueError, match="Division by zero"):
        check_multilinear(operator(undefined * u, u))


def test_multilinearity_of_deep_sum():
    x = variable("x", euclidean_space())
    value = x
    for _ in range(1200):
        value = value + x

    check_multilinear(operator(value, x))
    with pytest.raises(ValueError, match="multilinearity"):
        check_multilinear(operator(value * x, x))


def test_shared_expression_in_both_conjugation_contexts():
    u = variable("u", euclidean_space(scalar_type="complex"))
    shared = num(2) * u
    with pytest.raises(ValueError, match="complex linearity"):
        check_multilinear(operator(shared + conjugate(shared), u))


def test_group_reductions_of_deep_sum():
    x = variable("x", euclidean_space(3))
    i = index("i")
    term = index_sum(x[i], i)
    value = term
    expected = x[i]
    for _ in range(1200):
        value = value + term
        expected = expected + x[i]

    assert group_reductions(value) == (index_sum(expected, i),)


def test_structural_zero_deep_shared_sum():
    u = variable("u", euclidean_space())
    value = num(0) * u
    for _ in range(1200):
        value = value + value

    assert linearity.structural_zero(value)
    assert not linearity.structural_zero(value + u)
    assert not linearity.structural_zero(value / value)


def test_structural_zero_visits_shared_tensors_once(monkeypatch):
    x = variable("shared tensor", euclidean_space())
    value = num(0) * x
    levels = []
    for _ in range(32):
        value = tensor((value, value))
        levels.append(value)

    visits = []
    operands = linearity.linear_operands
    literal = linearity.literal_zero

    def counted(node):
        visits.append(node)
        return operands(node)

    def check_literal(node):
        assert node.is_terminal
        return literal(node)

    monkeypatch.setattr(linearity, "linear_operands", counted)
    monkeypatch.setattr(linearity, "literal_zero", check_literal)
    assert linearity.structural_zero(value)
    assert visits == [*reversed(levels), num(0) * x]


def test_structural_zero_precedes_nonlinear_factors():
    u, v = (variable(name, euclidean_space()) for name in "uv")
    z = zero((), (), (), "real")
    branches = conditional(less_than(v, num(0)), z, z)
    det = determinant(zero((2, 2), (), (), "real"))

    for factor in (z * v, branches, det):
        for value in (factor * (u * u), (u * u) * factor):
            check_multilinear(operator(value, u, v))
            assert simplify(value) is z

    with pytest.raises(ValueError, match="multilinearity"):
        check_multilinear(operator((u * u) * conditional(less_than(v, num(0)), z, v), u, v))


def test_zero_and_coefficient_have_different_support_requirements():
    u, v = (variable(name, euclidean_space()) for name in "uv")
    z = zero((), (), (), "real")
    check_multilinear(operator(z * u, u, v))
    check_multilinear(operator(u + z * v, u))

    with pytest.raises(ValueError, match="Unused"):
        check_multilinear(operator(u + z * v, u, v))

    with pytest.raises(ValueError, match="multilinearity"):
        check_multilinear(operator(u + num(1), u))


def test_structural_zero_precedes_complex_linearity():
    V = euclidean_space(scalar_type="complex")
    u, v = (variable(name, V) for name in "uv")
    factor = zero((), (), (), "complex") * v

    for value in (factor * conjugate(u), conjugate(u) * factor):
        check_multilinear(operator(value, u))

    with pytest.raises(ValueError, match="complex linearity"):
        check_multilinear(operator(conjugate(u), u))


def test_zero_requires_both_conditional_branches():
    u = variable("u", euclidean_space())
    predicate = less_than(u, num(0))
    z = zero((), (), (), "real")
    assert simplify(conditional(predicate, z, num(0))) is z
    one_branch = conditional(predicate, u, z)
    assert simplify(one_branch) is one_branch


def test_derivative_groups_mixed_components_but_varies_distinct_slots():
    V = euclidean_space()
    u, h = (variable(name, V) for name in "uh")
    L = variable("L", dual_space((V, V)))
    B = variable("B", tensor_product_space(dual_space(V), dual_space(V)))

    mixed = directional_derivative(apply(L, (u, u)), u, h)
    assert apply_derivatives(mixed) is apply(L, (h, h))

    separate = directional_derivative(apply(B, u, u), u, h)
    assert apply_derivatives(separate) is apply(B, h, u) + apply(B, u, h)


def test_derivative_of_explicit_determinant_rows():
    u, v, h = (variable(name, euclidean_space(2)) for name in "uvh")
    value = determinant(tensor((u, v)))
    derivative = apply_derivatives(directional_derivative(value, u, h))
    check_multilinear(operator(derivative, h, v))
    expected = determinant(tensor((h, v)))
    assert derivative is expected
    assert simplify(derivative) is expected
    assert optimise(derivative) is expected


def test_zero_integer_table_preserves_literal_entries():
    row = tensor((num(0), num(0)))
    table = tensor((row, row))
    x = variable("x", euclidean_space())
    assert simplify(table[0, 1]) is num(0)
    assert simplify(x * table) is zero((2, 2), (), (), "real")


def test_zero_determinant_requires_a_row():
    z = zero((), (), (), "real")
    assert simplify(determinant(zero((2, 2), (), (), "real"))) is z
    empty = determinant(zero((0, 0), (), (), "real"))
    assert simplify(empty) is empty

    u = variable("u", euclidean_space())
    with pytest.raises(ValueError, match="multilinearity"):
        check_multilinear(operator(empty * (u * u), u))


def test_determinant_rows():
    u, v = (variable(name, euclidean_space(2)) for name in "uv")
    value = determinant(tensor((u, v)))
    vanishing = determinant(tensor((zero((2,), (), (), "real"), v)))
    check_multilinear(operator(value + vanishing, u, v))

    with pytest.raises(ValueError, match="multilinearity"):
        check_multilinear(operator(determinant(tensor((u, u + u))), u))


def test_group_by_extent():
    i, j = index("i"), index("j")
    x, y = variable("x", euclidean_space(2)), variable("y", euclidean_space(3))
    a, b = index_sum(x[i], i), index_sum(y[j], j)
    first, second = group_reductions(a - b + a)
    assert first.extents == (2,)
    assert second == index_sum(-y[j], j)

    for expression in (a * b, a / b, abs(a), a + num(1)):
        with pytest.raises(ValueError, match="linear"):
            group_reductions(expression)


def test_group_reductions_ignores_structural_zeros():
    i = index("i")
    x, y = variable("x", euclidean_space(2)), variable("y", euclidean_space(3))
    a, b = index_sum(x[i], i), index_sum(y[i], i)
    z = zero((), (), (), "real")
    factor = z * variable("v", euclidean_space())

    for term in (z, factor * (b * b), (b * b) * factor):
        assert group_reductions(a + term) == (a,)


def test_group_reductions_preserves_shared_terms_and_coefficients():
    i, j = index("i"), index("j")
    x, y = variable("x", euclidean_space(2)), variable("y", euclidean_space(3))
    c = variable("c", euclidean_space())
    a, b = index_sum(x[i], i), index_sum(y[j], j)
    z = zero((), (), (), "real")

    first, second = group_reductions(tensor((c * a, b, a + a)))
    assert first == index_sum(tensor((c * x[i], z, x[i] + x[i])), i)
    assert second == index_sum(tensor((z, y[j], z)), j)


def test_group_reductions_aligns_repeated_axes_by_position():
    i, j = index("i"), index("j")
    x, y = variable("x", euclidean_space(2)), variable("y", euclidean_space(3))
    a = index_sum(x[i], i, 3)
    b = index_sum(y[j], 2, j)

    assert group_reductions(a + b) == (index_sum(x[i] + y[j], i, j),)


def test_group_sums_inside_a_component_tensor():
    i, q = index("i"), index("q")
    x = variable("x", euclidean_space(2, 3))
    y = variable("y", euclidean_space(2, 4))
    v = component_tensor(index_sum(x[i, q], q) + index_sum(y[i, q], q), i)

    a, b = group_reductions(v)
    assert a == index_sum(component_tensor(x[i, q], i), q)
    assert b == index_sum(component_tensor(y[i, q], i), q)


def test_extract_blocks_on_independent_grids():
    v = variable("v", euclidean_space(2))
    q = variable("q", euclidean_space(3))
    i, j = index("i"), index("j")
    left = index_sum(v[i], i)
    right = index_sum(q[j], j)
    a = operator(left + right, (v, q))

    blocks = extract_blocks(a)
    for field, expected in zip(a.bound(), (operator(left, v), operator(right, q)), strict=True):
        (value,) = extract_blocks(expected).values()
        assert blocks[field,] == value


def test_group_reductions_after_block_extraction():
    v = variable("v", euclidean_space(2))
    A = variable("A", euclidean_space(3, 2))
    B = variable("B", euclidean_space(4, 2))
    i, q = index("i"), index("q")
    left = index_sum(A[q, i] * v[i], i)
    right = index_sum(B[q, i] * v[i], i)
    a = operator(index_sum(left, q) + index_sum(right, q), v)

    (block,) = extract_blocks(a).values()
    assert block is component_tensor(index_sum(A[q, i], q) + index_sum(B[q, i], q), i)
    assert group_reductions(block) == (index_sum(A[q, ...], q), index_sum(B[q, ...], q))


def test_block_extraction_commutes_with_separating_sums():
    v = variable("v", euclidean_space(2))
    u = variable("u", euclidean_space(3))
    i, j = index("i"), index("j")
    together = index_sum(v[i] * u[j], i, j)
    apart = index_sum(v[i], i) * index_sum(u[j], j)

    for body in (together, apart):
        (block,) = extract_blocks(operator(body, v, u)).values()
        assert block is component_tensor(num(1), 2, 3)
