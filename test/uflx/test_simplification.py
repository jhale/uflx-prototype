"""Algebraic simplification and preservation of index bindings."""

from uflx._src.optimisation.simplification import factor_measure
from uflx.arithmetic import num, square_root
from uflx.forms import operator, variable
from uflx.nodes import ComponentTensor, Zero
from uflx.optimisation import optimise, reduce_tensors, simplify
from uflx.spaces import euclidean_space
from uflx.tensors import (
    broadcast_to,
    component_tensor,
    determinant,
    identity,
    index,
    index_sum,
    inverse,
    tensor,
    transpose,
    value_basis,
)

from .library import RuntimeArray, RuntimeExtent
from .spaces import space


def test_inverse_products_preserve_tangent_projection():
    J = variable("J", euclidean_space(3, 2))
    K = inverse(J)
    assert optimise(K @ J) is identity(2)
    assert optimise(J @ K) is J @ K
    A = variable("A", euclidean_space(2, 2))
    assert optimise(A @ inverse(A)) is identity(2)
    assert optimise(inverse(A) @ A) is identity(2)
    i = index("i")
    assert optimise(index_sum(J[i, 1] * K[0, i], i)) is num(0)
    B = variable("B", euclidean_space(3, 2))
    assert optimise(K @ B) is K @ B


def test_inverse_contraction_through_products_and_sums():
    i, j, k = map(index, "ijk")
    J = variable("J", euclidean_space(3, 2))
    K = inverse(J)
    x = variable("x", euclidean_space(2))
    a = variable("a", euclidean_space())
    assert optimise(K @ (J @ x)) is x
    assert optimise((x @ K) @ J) is x
    y = variable("y", euclidean_space(2))
    assert optimise((x @ K) @ (J @ y)) is x @ y
    assert optimise(index_sum(J[k, j] * a * K[i, k] * x[j], j, k)) is a * x[i]
    assert optimise(index_sum(K[i, k] * J[k, i], i, k)) is num(2)
    assert optimise(index_sum(K[i, k] * a * J[k, j], k)) is identity(2)[i, j] * a

    weight = variable("w", euclidean_space(3))
    weighted = index_sum(K[i, k] * weight[k] * J[k, j], k)
    assert optimise(weighted) is weighted
    repeated = index_sum(K[i, k] * J[k, j] * J[k, j], k)
    assert optimise(repeated) is repeated


def test_inverse_product_with_varying_matrix():
    i = index("i")
    J = variable("J", euclidean_space(3, 3, 2))[i, ...]
    varying = index_sum(inverse(J)[0, i] * J[i, 1], i)
    assert optimise(varying) is simplify(varying)


def test_embedded_measure_weights():
    J = variable("J", euclidean_space(3, 2))
    density = optimise(square_root(determinant(transpose(J) @ J)))
    a, b = (variable(name, euclidean_space()) for name in "ab")
    assert optimise((a / density) * density) is a
    assert optimise(density * ((a / density) * (b / density))) is (a * b) * (num(1) / density)
    mixed = (a / density + b) * density
    assert optimise(mixed) is mixed


def test_real_measure_weights():
    a, b, d = (variable(name, euclidean_space()) for name in "abd")
    sign = abs(d) / d
    reciprocal = num(1) / abs(d)
    original = (a * (b / d)) * abs(d)
    assert simplify(original) is original
    assert optimise(original) is (a * b) * sign
    assert optimise(abs(d) * (a / d + b / d)) is (a + b) * sign
    assert optimise((a / d) * (b / d) * abs(d)) is (a * b) * reciprocal
    assert factor_measure(a / d / d, abs(d), b / d / d) == (
        a * b,
        reciprocal * (reciprocal * reciprocal),
    )
    mixed = (a / d + b) * abs(d)
    assert optimise(mixed) is mixed
    z = variable("z", euclidean_space(scalar_type="complex"))
    complex_weight = (a / z) * (b / z) * abs(z)
    assert optimise(complex_weight) is complex_weight


def test_measure_divisor_must_be_independent_of_the_contraction():
    i, j = index("i"), index("j")
    a, d = (variable(name, euclidean_space(3)) for name in "ad")
    total = index_sum(a[i] / d[j], i)
    assert optimise(total * abs(d[j])) is index_sum(a[i], i) * (abs(d[j]) / d[j])
    bound = index_sum(a[i] / d[i], i) * abs(d[i])
    assert optimise(bound) is bound
    empty = variable("empty", euclidean_space(0))
    expr = index_sum(empty[i] / d[j], i) * abs(d[j])
    assert optimise(expr) is expr


def test_tensor_of_zeros_preserves_indices_arguments_and_scalar_type():
    i = index("i")
    V = space("V", None, scalar_type="complex")
    z = Zero((), ((i, 3),), (V,), "complex")
    row = tensor((z, z))
    assert optimise(tensor((row, row))) is Zero((2, 2), ((i, 3),), (V,), "complex")


def test_indexed_zero_keeps_shape_type_and_free_indices():
    i = index("i")
    x = variable("x", space("V", None, scalar_type="real"))
    component = broadcast_to(num(0.0), (3,))[i]
    product = component * (num(1j) * x)
    result = simplify(product)
    assert result is Zero((), ((i, 3),), (), "complex")
    assert simplify(index_sum(product, i)) is Zero((), (), (), "complex")


def test_zero_product_preserves_form_axis():
    V = space("V", None, scalar_type="real")
    v = variable("v", V)
    linear = operator(v, v)
    assert simplify(num(0) * linear) is Zero((), (), (V,), "real")
    assert simplify(linear * num(1.0)) is linear


def test_tensor_reduction_preserves_scalar_arithmetic():
    x = variable("x", euclidean_space(3))
    i = index("i")
    ratios = component_tensor(num(0) / x[i], i)
    assert reduce_tensors(ratios[1]) is num(0) / x[1]
    assert simplify(ratios[1]) is Zero((), (), (), "real")


def test_tensor_projection():
    V = space("vector", None, (3,))
    a, b = variable("a", V), variable("b", V)
    i, j = index("i"), index("j")
    rows = tensor((a, b))
    assert reduce_tensors(rows[1]) is b
    assert reduce_tensors(rows[0, j]) is a[j]
    assert reduce_tensors(rows[i, j]) is rows[i, j]
    assert reduce_tensors(tensor((rows, rows))[1, 0, 2]) is a[2]


def test_tensor_projection_preserves_type_and_drops_unused_indices():
    i = index("i")
    a = variable("a", space("vector", None, (3,)))
    entries = tensor((Zero((), (), (), "real"), a[i]))
    projected = reduce_tensors(entries[0])
    assert projected is Zero((), (), (), "complex")
    assert component_tensor(projected, *entries.free_indices).value_shape == (3,)


def test_tensor_reconstruction():
    a = variable("a", space("matrix", None, (2, 3)))
    i = index("i")
    assert reduce_tensors(tensor((a[0], a[1]))) is a
    for build in (component_tensor, lambda e, i: ComponentTensor(e, ((i, 3),))):
        rows = tuple(build(a[k, i], i) for k in range(2))
        assert rows[0] is a[0]
        assert reduce_tensors(tensor(rows)) is a
    assert reduce_tensors(tensor(tuple(a[i, j] for j in range(3)))) is a[i]
    rows = tuple(tensor(tuple(a[k, j] for j in range(3))) for k in range(2))
    assert reduce_tensors(tensor(rows)) is a


def test_tensor_reconstruction_requires_one_complete_ordered_source():
    V = space("vector", None, (2,))
    a, b = variable("a", V), variable("b", V)
    assert reduce_tensors(tensor((a[0], a[1]))) is a
    for entries in ((a[0],), (a[1], a[0]), (a[0], a[0]), (a[0], b[1])):
        t = tensor(entries)
        assert reduce_tensors(t) is t


def test_tensor_beta_substitutes_simultaneously():
    a = variable("a", space("matrix", None, (3, 3)))
    i, j = index("i"), index("j")
    t = component_tensor(-a[i, j], i, j)
    assert reduce_tensors(t[j, i]) is -a[j, i]
    assert reduce_tensors(t[i, i]) is -a[i, i]
    assert reduce_tensors(t[1][j]) is -a[1, j]


def test_tensor_beta_avoids_capture_by_inner_sum():
    a = variable("a", space("matrix", None, (3, 3)))
    i, j = index("i"), index("j")
    rows = component_tensor(index_sum(a[i, j], j), i)
    result = reduce_tensors(rows[j])
    (k,) = result.opened.indices
    assert k != j
    assert result is index_sum(a[j, k], k)


def test_project_tensor_valued_index_sum():
    a = variable("a", space("matrix", None, (2, 3)))
    i, j = index("i"), index("j")
    total = index_sum(component_tensor(a[i, j], j), i)
    assert reduce_tensors(total[1]) is index_sum(a[i, 1], i)
    # The selector is free outside the sum, even when it shares the bound name.
    result = simplify(total[i])
    (k,) = result.opened.indices
    assert k != i
    assert result is index_sum(a[k, i], k)
    # Even a selector taken from the sum's cached view stays free.
    (selector,) = total.opened.indices
    assert reduce_tensors(total[selector]) is index_sum(a[i, selector], i)


def test_tensor_eta_requires_independent_axes_in_order():
    a = variable("a", space("matrix", None, (2, 3)))
    i, j = index("i"), index("j")
    assert reduce_tensors(component_tensor(a[i, j], i, j)) is a
    assert reduce_tensors(transpose(a)) is transpose(a)
    assert reduce_tensors(transpose(transpose(a))) is a

    # Here i also chooses a row, so removing the binder would leave i free.
    family = broadcast_to(a[i, 0], (2,))
    diagonal = component_tensor(family[i], i)
    assert reduce_tensors(diagonal) is diagonal


def test_identity_contractions():
    v = variable("v", space("vector", None, (3,)))
    a = variable("a", space("matrix", None, (3, 2)))
    i, j = index("i"), index("j")
    I = identity(3)
    assert reduce_tensors(I @ v) is not v
    assert simplify(I @ v) is v
    assert simplify(v @ I) is v
    assert simplify(I @ a @ identity(2)) is a
    assert simplify(I @ I) is I
    assert simplify(index_sum(I[1, i] * v[i], i)) is v[1]
    assert simplify(index_sum(v[i] * I[i, 1], i)) is v[1]
    assert simplify(index_sum(I[i, i], i)) is num(3)
    assert simplify(index_sum(I[i, j] * I[i, j], i, j)) is num(3)


def test_identity_contraction_respects_scope_and_other_sums():
    a = variable("a", space("matrix", None, (3, 3)))
    i, j, k = index("i"), index("j"), index("k")
    I = identity(3)
    assert simplify(index_sum(I[i, j] * a[i, j], i, j)) is index_sum(a[j, j], j)
    rows = index_sum(a[i, j], j)
    result = simplify(index_sum(I[i, j] * rows, i))
    (l,) = result.opened.indices
    assert l != j
    assert result is index_sum(a[j, l], l)
    for expr in (I[i, j] + a[i, j], a[i, j] * a[j, i], I[j, k] * a[i, k]):
        total = index_sum(expr, i)
        assert simplify(total) is total


def test_value_basis_contractions():
    a, b, i, j, k = map(index, "abijk")
    for shape in ((2, 3), (2, 2, 2)):
        V = euclidean_space(*shape)
        E = value_basis(V)
        axes = (i, j, k)[: len(shape)]
        gram = index_sum(E[a, *axes] * E[b, *axes], *axes)
        assert optimise(gram) is identity(E.value_shape[0])[a, b]

    # A constant basis may repeat an independent component.
    x, y = identity(2)[0], identity(2)[1]
    z = tensor((num(0), num(0)))
    E = simplify(tensor((tensor((x, z)), tensor((y, x)), tensor((z, y)))))
    gram = index_sum(E[a, i, j] * E[b, i, j], i, j)
    metric = tensor(
        tuple(tensor(tuple(map(num, row))) for row in ((1, 0, 0), (0, 2, 0), (0, 0, 1)))
    )
    assert optimise(gram) is metric[a, b]
    assert (
        optimise(index_sum(E[a, i, j] * E[a, i, j], i, j)) is tensor(tuple(map(num, (1, 2, 1))))[a]
    )


def test_constant_contraction_keeps_runtime_indices_and_argument_order():
    i, j = index("i"), index("j")
    A = tensor((tensor((num(2), num(3))), tensor((num(-1), num(4)))))
    V, W = space("V", None, (2,)), space("W", None, (2,))
    v, w = variable("v", V), variable("w", W)
    x, y = operator(v, v)[j], operator(w, w)[j]
    expression = index_sum((x * A[i, j]) * (A[i, j] * y), i, j)
    result = optimise(expression)
    assert result is index_sum(tensor((num(5), num(25)))[j] * (x * y), j)
    assert result.argument_spaces == (V, W)
    assert optimise(result) is result


def test_disjoint_literal_contractions_stay_factored():
    i, j, k, q = map(index, "ijkq")
    A = tensor(tuple(tensor((num(n), num(2))) for n in range(6)))
    B = tensor(tuple(tensor((num(n), num(3))) for n in range(6)))
    a = tensor(tuple(num(n + 2) for n in range(6)))
    b = tensor(tuple(num(n + 3) for n in range(6)))
    result = optimise(index_sum(A[i, k] * B[j, q], k, q))
    assert result in (a[i] * b[j], b[j] * a[i])


def test_constant_contraction_does_not_expand_a_large_outer_product():
    a, b, c, d, i = map(index, "abcdi")
    E = value_basis(euclidean_space(2, 2))
    expr = index_sum(E[a, b, i] * E[c, d, i], i)
    assert optimise(expr) is expr


def test_constant_contraction_respects_shared_products():
    i = index("i")
    x = tensor((num(2), num(-3)))[i]
    square = index_sum(x * x, i)
    assert simplify(square) is square
    assert optimise(square) is num(13)
    for _ in range(50):
        x = x * x
    expr = index_sum(x, i)
    assert optimise(expr) is expr


def test_full_contraction_of_symmetric_parts():
    V = space("matrix", None, (3, 3), "real")
    a, b = (variable(name, V) for name in ("a", "b"))
    i, j = index("i"), index("j")
    half = num(0.5)
    left = half * (a[i, j] + a[j, i])
    right = (b[j, i] + b[i, j]) * half
    full = index_sum(left * right, i, j)
    assert simplify(full) is full
    assert optimise(full) is half * index_sum(a[i, j] * (b[j, i] + b[i, j]), i, j)
    k, l = index("k"), index("l")
    strain_a = component_tensor(left, i, j)
    strain_b = component_tensor(right, i, j)
    assert optimise(index_sum(strain_a[k, l] * strain_b[k, l], k, l)) is half * index_sum(
        a[k, l] * (b[l, k] + b[k, l]), k, l
    )
    reduction = index_sum(left * right, i)
    # Partial contraction only extracts the two halves.
    assert optimise(reduction) is num(0.25) * index_sum(
        (a[i, j] + a[j, i]) * (b[j, i] + b[i, j]), i
    )
    indexed_matrix = broadcast_to(a[i, j], (3, 3))
    dependent = indexed_matrix[i, j] + indexed_matrix[j, i]
    full = index_sum(dependent * right, i, j)
    assert optimise(full) is half * index_sum(dependent * (b[j, i] + b[i, j]), i, j)


def test_symmetric_contraction_with_scalar_factors():
    a, b = (variable(name, euclidean_space(3, 3)) for name in ("a", "b"))
    p = variable("p", euclidean_space())
    q = variable("q", euclidean_space(3))
    i, j, k = map(index, "ijk")
    left = a[i, j] + a[j, i]
    right = b[i, j] + b[j, i]
    contract = lambda x: index_sum(x, i, j)
    reduced = contract(a[i, j] * right)

    half = num(1) / num(2)
    assert optimise(contract((half * left) * (right * half))) is num(0.5) * reduced
    assert optimise(contract((left / num(2)) * (right / num(2)))) is num(0.5) * reduced
    assert optimise(contract((p * left) * (right * q[k]))) is num(2.0) * (p * q[k]) * reduced
    assert optimise(contract(left * left)) is num(2.0) * contract(a[i, j] * left)

    # A nested sum can bind the same names independently.
    weight = contract(left)
    assert optimise(contract(weight * left * right)) is num(2.0) * weight * reduced
    for body in (q[i] * left * right, left * (right / q[j]), left * operator(p, p) * right):
        expr = contract(body)
        assert optimise(expr) is expr


def test_symmetric_contraction_keeps_division_inside_a_possibly_empty_sum():
    p = variable("p", euclidean_space())
    i, j = index("i"), index("j")
    for n in (0, RuntimeExtent("n")):
        x = RuntimeArray("x", (n, n))
        symmetric = x[i, j] + x[j, i]
        expr = index_sum((symmetric / p) * symmetric, i, j)
        assert optimise(expr) is expr


def test_literal_coefficients_fold_only_when_exact():
    assert optimise(num(3) / num(4)) is num(0.75)
    assert optimise(num(0.25) * num(0.25)) is num(0.0625)
    x = variable("x", euclidean_space())
    for expr in (
        num(1) / num(3),
        num(1) / num(0),
        num(0.1) + num(0.2),
        num(0.1) * num(0.1),
        num(0.1) * (num(0.1) * x),
        num(1e300) * num(1e300),
    ):
        assert optimise(expr) is expr


def test_collect_scalar_terms():
    x, y, z = (variable(name, euclidean_space()) for name in "xyz")
    expr = x * y + z + y * x
    assert simplify(expr) is expr
    assert optimise(expr) is num(2.0) * (x * y) + z
    assert optimise(x * y + z * x) is (y + z) * x
    assert optimise(x * x * y + y * x) is (x + num(1)) * (x * y)
    assert optimise(num(0.5) * (x + x)) is x
    assert optimise((x + x) * num(0.5)) is x
    assert optimise(x * num(0.5) + x * num(0.5)) is x


def test_collect_preserves_indices_and_argument_order():
    i = index("i")
    x = variable("x", euclidean_space(3))[i]
    assert optimise(x - x) is Zero((), ((i, 3),), (), "real")
    V = euclidean_space()
    v, w = variable("v", V), variable("w", V)
    a, b = operator(v, v), operator(w, w)
    # These have identical slot spaces, but opposite slot order.
    expr = a * b + b * a
    assert optimise(expr) is expr


def test_collect_shared_powers():
    x, y, z = (variable(name, euclidean_space()) for name in "xyz")
    for _ in range(50):
        x = x * x
    assert optimise(x * y + z * x) is (y + z) * x


def test_extract_independent_scale():
    i, j = index("i"), index("j")
    x, y = (variable(name, euclidean_space(3)) for name in "xy")
    assert optimise(index_sum(x[i] * y[j], i)) is y[j] * index_sum(x[i], i)
    assert optimise(index_sum(y[j] * x[i], i)) is y[j] * index_sum(x[i], i)
    for n in (0, RuntimeExtent("n")):
        v = RuntimeArray("v", (n,))
        expr = index_sum((num(1) / y[j]) * v[i], i)
        assert optimise(expr) is expr


def test_separate_independent_sums():
    i, j, k = map(index, "ijk")
    x, y, z = (variable(name, euclidean_space(3)) for name in "xyz")
    A = variable("A", euclidean_space(3, 3))
    assert optimise(index_sum(x[i] * y[j], i, j)) is index_sum(x[i], i) * index_sum(y[j], j)

    # The first and last factors are coupled through j, even with y in between.
    expr = index_sum(A[i, j] * y[k] * x[j], k, i, j)
    expected = index_sum(A[i, j] * x[j], i, j) * index_sum(y[k], k)
    assert optimise(expr) is expected
    assert optimise(expected) is expected

    joined = index_sum(x[i] * z[k] * A[i, j] * A[j, k], i, j, k)
    assert optimise(joined) is joined


def test_separate_sums_with_shared_free_index():
    i, j, k = map(index, "ijk")
    A = variable("A", euclidean_space(3, 3))
    expr = index_sum(A[i, k] * A[j, k], i, j)
    column = index_sum(A[i, k], i)
    assert optimise(expr) is column * column


def test_separation_preserves_possibly_empty_ranges():
    i, j = index("i"), index("j")
    x = variable("x", euclidean_space(3))
    for n in (0, RuntimeExtent("n")):
        v = RuntimeArray("v", (n,))
        expr = index_sum(v[i] * (num(1) / x[j]), i, j)
        assert optimise(expr) is expr


def test_separation_preserves_interleaved_operator_slots():
    i, j = index("i"), index("j")
    v = variable("v", euclidean_space(3))
    field = operator(v, v)
    expr = index_sum(field[i] * field[j] * field[i], i, j)
    assert optimise(expr) is expr


def test_nested_sum_factors_into_two_dot_products():
    i, j = index("i"), index("j")
    x, y, z = (variable(name, euclidean_space(3)) for name in "xyz")
    expr = index_sum(z[i] * index_sum(y[j] * x[i] * z[j], j), i)
    assert optimise(expr) is (y @ z) * (z @ x)


def test_extract_scale_only_from_product_leaves():
    i = index("i")
    x = variable("x", euclidean_space(3))
    a = variable("a", euclidean_space())
    body = x[i] * a * (a + x[i])
    assert optimise(index_sum(body, i)) is a * index_sum(x[i] * (a + x[i]), i)

    for _ in range(50):
        body = body * body

    result = optimise(index_sum(body, i))
    assert optimise(result) is result


def test_fixed_points_are_specific_to_the_algebra_rule(monkeypatch):
    from uflx._src.binding import scope
    from uflx.algorithms import rewrite

    v = variable("fixed-point", euclidean_space(2))
    i = index("axis")
    total = index_sum(v[i] * num(1), i)
    assert reduce_tensors(total) is total

    def unexpected(*args):
        raise AssertionError("a normal subtree was reopened")

    with monkeypatch.context() as patch:
        patch.setattr(scope, "open_fields", unexpected)
        assert reduce_tensors(total + total) is total + total

    assert simplify(total) is index_sum(v[i], i)

    # Public callbacks must still see every operand, even on a repeated call.
    seen = []

    def visit(node):
        if node is v:
            seen.append(node)
        return node

    assert rewrite(total, visit) is total
    assert rewrite(total, visit) is total
    assert seen == [v, v]


def test_optimise_deep_scalar_sum():
    expr = num(1)
    for i in range(1200):
        expr = expr + variable(("long sum", i), euclidean_space())

    assert optimise(expr) is expr


def test_collect_terms_exposed_by_local_rewrites():
    a, b, x, y = (variable(("exposed", name), euclidean_space()) for name in "abxy")
    prefix = a * x + b
    expected = (x + y) * a + b
    assert optimise((prefix + num(0)) + a * y) is expected
    assert optimise(prefix * num(1) + a * y) is expected


def test_collect_interior_sums():
    a, b, x, y = (variable(("interior", name), euclidean_space()) for name in "abxy")
    assert optimise((a + a) + (num(2) + num(3))) is num(2.0) * a + num(5.0)
    assert optimise((a + b * num(0)) + x) is a + x
    # A prefix left uncollected in a larger sum can still be optimised on its own.
    prefix = a * x + b * x
    assert optimise(prefix + a * y + a * b) is (x + y + b) * a + b * x
    assert optimise(prefix) is (a + b) * x


def test_collect_shared_prefix_in_either_output_order():
    for reverse in (False, True):
        a, b, x, y = (variable(("prefix", reverse, name), euclidean_space()) for name in "abxy")
        prefix = a * x + b * x
        total = prefix + a * y + a * b
        factored = (a + b) * x
        expected = factored + (y + b) * a

        if reverse:
            assert optimise(total) is (x + y + b) * a + b * x
            assert optimise(tensor((total, prefix))) is tensor((expected, factored))
        else:
            assert optimise(tensor((prefix, total))) is tensor((factored, expected))
            assert optimise(total) is (x + y + b) * a + b * x


def test_collect_preserves_unfactored_shared_sum():
    a, b, x, y = (variable(("shared", name), euclidean_space()) for name in "abxy")
    prefix = a * x + b
    total = prefix + a * y

    assert optimise(tensor((total, prefix))) is tensor((total, prefix))
    assert optimise(tensor((prefix, total))) is tensor((prefix, total))
    assert optimise(total) is (x + y) * a + b


def test_collect_shared_sum_inside_form():
    a, b, x, y = (variable(("inside", name), euclidean_space()) for name in "abxy")
    prefix = a * x + b * x
    factored = (a + b) * x
    expression = operator(tensor((prefix + a * y + a * b, prefix)), x)
    expected = operator(tensor((factored + (y + b) * a, factored)), x)

    assert optimise(expression) is expected
    assert optimise(expected) is expected


def test_collect_rewritten_prefix_is_local_to_its_consumer():
    a, b, x, y = (variable(("local", name), euclidean_space()) for name in "abxy")
    prefix = (a * x + num(0)) + b
    reduced = a * x + b
    total = reduced + a * y
    other = (x + y) * a + b

    assert optimise(tensor((prefix, prefix + a * y, total))) is tensor((reduced, total, other))
    assert optimise(tensor((total, prefix + a * y, prefix))) is tensor((other, total, reduced))


def test_collect_direct_factors():
    a, b, x = (variable(("direct", name), euclidean_space()) for name in "abx")
    for e in (a * b, a + b):
        for product in (x * e, e * x):
            assert optimise(product + e) is (x + num(1)) * e
            assert optimise(e + product) is (num(1) + x) * e


def test_collect_work_scales_with_terms(monkeypatch):
    from uflx._src.optimisation import simplification

    factors = simplification._factors
    visits = 0

    def count(node, done):
        nonlocal visits
        visits += 1
        return factors(node, done)

    monkeypatch.setattr(simplification, "_factors", count)
    for n in (32, 64, 128):
        terms = [variable(("scaling", n, i), euclidean_space()) for i in range(n)]
        chain = shared = terms[0]
        for x in terms[1:]:
            chain = chain + x
            shared = shared * x + shared
        balanced = terms
        while len(balanced) > 1:
            balanced = [a + b for a, b in zip(balanced[::2], balanced[1::2], strict=True)]

        for expr in (chain, balanced[0], shared):
            visits = 0
            optimise(expr)
            assert visits <= 2 * n

        # Each pair shares a different factor. Rebuilding the whole sum
        # after each extraction would still cost quadratic work.
        pairs = [variable(("pair", n, i // 2), euclidean_space()) * x for i, x in enumerate(terms)]
        paired = pairs[0]
        for product in pairs[1:]:
            paired = paired + product
        visits = 0
        optimise(paired)
        assert visits <= 8 * n


def test_factor_counts_share_product_subgraphs():
    from uflx._src.optimisation.simplification import _factors

    x = variable("x", euclidean_space())
    product = x
    for _ in range(1200):
        product = product * product

    done = {}
    assert _factors(product, done) == {x: 2**1200}
    assert len(done) == 1201


def test_scale_hoisting_preserves_equal_form_slots():
    from uflx.forms import apply
    from uflx.passes import expand_applications

    v, a, b = (variable(name, euclidean_space(2)) for name in "vab")
    i = index("i")
    field = operator(v, v)
    scale = operator(v[0], v)
    c = variable("c", euclidean_space())
    product = index_sum(field[i] * c * scale, i)

    # Moving scale to the front would silently give the first argument to scale.
    applied = expand_applications(apply(optimise(product), a, b))
    assert optimise(applied) is optimise(c * index_sum(a[i] * b[0], i))
