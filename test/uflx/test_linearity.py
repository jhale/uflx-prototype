# SPDX-License-Identifier: MIT
"""Linear combinations of sums and independent argument slots."""

import pytest

from uflx.arithmetic import conditional, less_than, num, zero
from uflx.forms import dual_space, form, function, partial, tensor_product, value_space
from uflx.optimisation import check_multilinear, extract_blocks, group_reductions, simplify
from uflx.tensors import component_tensor, determinant, index, index_sum, tensor


def test_nonlinear_parameter_before_tensor_extraction():
    x, y = (function(value_space((2,)), name) for name in "xy")
    k = function(value_space(), "k")
    square = form(k * k, k)
    a = form(partial(square, k) * (x @ y), k, x, y)

    with pytest.raises(ValueError, match="multilinearity"):
        extract_blocks(a)

    c = function(value_space(), "c")
    supplied = partial(a, c)
    check_multilinear(supplied)
    expected = form(c * c * (x @ y), x, y)
    assert extract_blocks(supplied) == extract_blocks(expected)

    # Expanding an application inside an explicit form keeps its original block keys.
    nested = form(partial(square, c) * (x @ y), x, y)
    assert extract_blocks(nested)[nested.bound()] == extract_blocks(expected)[expected.bound()]


def test_dual_pairing_groups_mixed_components():
    V = value_space()
    u, v, p = (function(V, name) for name in "uvp")
    op = function(dual_space((V, V)), "op")
    pair = partial(op, (u, p))
    check_multilinear(form(pair, op, (u, p)))

    with pytest.raises(ValueError, match="multilinearity"):
        check_multilinear(form(pair, op, u, p))

    # Distinct dual factors each take one independent argument.
    B = function(tensor_product(dual_space(V), dual_space(V)), "B")
    check_multilinear(form(partial(B, u, v), B, u, v))
    with pytest.raises(ValueError, match="multilinearity"):
        check_multilinear(form(partial(B, u, u), u))


def test_mixed_slot():
    u, p, v = (function(value_space(), name) for name in "upv")
    check_multilinear(form(u * v + p * v, (u, p), v))
    with pytest.raises(ValueError, match="multilinearity"):
        check_multilinear(form(u * p, (u, p)))

    with pytest.raises(ValueError, match="Unused"):
        check_multilinear(form(u, u, v))


def test_nested_blocks():
    v, u = (function(value_space((2,)), name) for name in "vu")
    p = function(value_space((3,)), "p")
    r = function(value_space(), "r")
    a = form(tensor((v @ u, r * u[0])), ((v, p), r), u)
    v, p, r, u = a.bound()
    blocks = extract_blocks(a)
    assert list(blocks) == [(v, u), (p, u), (r, u)]
    assert blocks[v, u].value_shape == (2, 2, 2)
    assert blocks[p, u] == zero((3, 2, 2), (), (), "real")
    assert blocks[r, u].value_shape == (2, 2)
    assert simplify(blocks[r, u][0, 1]) == num(1)


def test_zero_branch():
    u, k = (function(value_space(), name) for name in "uk")
    predicate = less_than(k, num(0))
    check_multilinear(form(conditional(predicate, u, num(0)), u))

    with pytest.raises(ValueError, match="multilinearity"):
        check_multilinear(form(conditional(predicate, u, num(1)), u))

    with pytest.raises(ValueError, match="Nonlinear"):
        check_multilinear(form(conditional(less_than(u, num(0)), u, num(0)), u))


def test_determinant_rows():
    u, v = (function(value_space((2,)), name) for name in "uv")
    value = determinant(tensor((u, v)))
    vanishing = determinant(tensor((zero((2,), (), (), "real"), v)))
    check_multilinear(form(value + vanishing, u, v))

    with pytest.raises(ValueError, match="multilinearity"):
        check_multilinear(form(determinant(tensor((u, u + u))), u))


def test_group_by_extent():
    i, j = index("i"), index("j")
    x, y = function(value_space((2,)), "x"), function(value_space((3,)), "y")
    a, b = index_sum(x[i], i), index_sum(y[j], j)
    first, second = group_reductions(a - b + a)
    assert first.extents == (2,)
    assert second == index_sum(-y[j], j)

    for expression in (a * b, a / b, abs(a), a + num(1)):
        with pytest.raises(ValueError, match="linear"):
            group_reductions(expression)


def test_group_sums_inside_a_component_tensor():
    i, q = index("i"), index("q")
    x = function(value_space((2, 3)), "x")
    y = function(value_space((2, 4)), "y")
    v = component_tensor(index_sum(x[i, q], q) + index_sum(y[i, q], q), i)

    a, b = group_reductions(v)
    assert a == index_sum(component_tensor(x[i, q], i), q)
    assert b == index_sum(component_tensor(y[i, q], i), q)


def test_extract_blocks_on_independent_grids():
    v = function(value_space((2,)), "v")
    q = function(value_space((3,)), "q")
    i, j = index("i"), index("j")
    left = index_sum(v[i], i)
    right = index_sum(q[j], j)
    a = form(left + right, (v, q))

    blocks = extract_blocks(a)
    for field, expected in zip(a.bound(), (form(left, v), form(right, q)), strict=True):
        (value,) = extract_blocks(expected).values()
        assert blocks[field,] == value
