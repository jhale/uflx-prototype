# SPDX-License-Identifier: MIT
"""Expression cases from the case-by-case classic UFL audit."""

from math import factorial

import basix
import numpy as np
import pytest

from uflx._src.tensors import permutation_tensor
from uflx.algorithms import reduce_tensors, simplify
from uflx.arithmetic import conditional, less_than, num
from uflx.calculus import coordinate, directional_derivative, gradient, integral
from uflx.forms import function
from uflx.geometry import create_mesh, euclidean_space, jacobian
from uflx.nodes import Division, Zero
from uflx.passes import apply_derivatives, lower
from uflx.tensors import component_tensor, index, index_sum, tensor
from uflx_basix.cells import create_topology
from uflx_basix.spaces import function_space, tensor_product
from uflx_jax_compiler.interpreter import trace

from ..testutil import table
from ..uflx.spaces import space


# test_arithmetic.py: same-index operations are explicit tensor constructions.
@pytest.mark.parametrize("operation", ["multiply", "divide"])
@pytest.mark.parametrize("shape", [(3,), (2, 3)])
def test_entrywise_arithmetic(operation, shape):
    a = np.arange(1, np.prod(shape) + 1, dtype=float).reshape(shape)
    b = a + 3
    A, B = table(a.tolist()), table(b.tolist())
    axes = tuple(index(f"i{axis}") for axis in range(len(shape)))
    if operation == "multiply":
        expression = component_tensor(A[axes] * B[axes], axes)
        expected = a * b
    else:
        expression = component_tensor(A[axes] / B[axes], axes)
        expected = a / b
    np.testing.assert_allclose(trace(lower(expression))(), expected)


# test_remove_component_tensors.py: selecting i must discharge i from Zero.
@pytest.mark.parametrize("x", [-2.0, 2.0])
def test_component_selection_through_a_conditional_zero(x):
    domain = euclidean_space((2,))
    u = coordinate(domain)
    i = index("i")
    z = Zero((), ((i, 2),), (), "real")
    expression = component_tensor(conditional(less_than(num(0), u[0]), z, u[i]), (i,))[0]
    reduced = reduce_tensors(expression)
    assert reduced.free_indices == ()
    np.testing.assert_allclose(trace(lower(reduced), domain)(np.array([x, 5.0])), 0 if x > 0 else x)


# test_expand_indices.py: gradient of a value always appends its coordinate axis.
@pytest.mark.parametrize("rank", [0, 1, 2])
def test_laplacian_of_indexed_tensor(rank):
    domain = euclidean_space((2,))
    x, y = coordinate(domain)[0], coordinate(domain)[1]
    f = num(3) * x * x + num(5) * y * y
    i = index("i")
    if rank == 0:
        value, expected = f, 16
    elif rank == 1:
        value, expected = tensor((f, num(2) * f)), [16, 32]
    else:
        value = tensor((tensor((f, -f)), tensor((num(2) * f, f))))
        expected = [[16, -16], [32, 16]]
    body = gradient(gradient(value, domain), domain)
    names = tuple(index(f"r{axis}") for axis in range(rank))
    summed = index_sum(body[(*names, i, i)], (i,))
    expression = component_tensor(summed, names) if names else summed
    np.testing.assert_allclose(trace(lower(expression), domain)(np.array([0.3, 0.4])), expected)


# Independent differentiation of first and second derivatives of cell Jacobians.
# The legacy Boolean toggles select UFL preprocessing passes with different contracts.
@pytest.mark.parametrize(
    "kind,gdim",
    [
        ("interval", 1),
        ("interval", 2),
        ("interval", 3),
        ("triangle", 2),
        ("triangle", 3),
        ("tetrahedron", 3),
    ],
)
@pytest.mark.parametrize("degree,order", [(1, 1), (2, 1), (3, 1), (2, 2), (3, 2)])
def test_cell_jacobian_derivatives_are_independent_of_a_field(kind, gdim, degree, order):
    cell_type = getattr(basix.CellType, kind)
    topology = create_topology(cell_type)
    cell = topology.cell_types[0]
    element = basix.create_element(
        basix.ElementFamily.P, cell_type, degree, basix.LagrangeVariant.equispaced
    )
    ambient = euclidean_space((gdim,))
    X = function(tensor_product(function_space(topology, element), ambient), "X")
    mesh = create_mesh(X, ambient)
    V = function_space(topology, element)
    u, h = function(V, "u"), function(V, "h")
    expression = jacobian(mesh[0])
    for _ in range(order):
        expression = gradient(expression, cell)
    variation = apply_derivatives(directional_derivative(expression, u, h))
    assert variation.value_shape == (gdim, *((cell.dimension,) * (order + 1)))
    np.testing.assert_array_equal(trace(lower(variation))(), np.zeros(variation.value_shape))


# test_simplify.py: scalar rewrites preserve the value while construction retains the graph.
@pytest.mark.parametrize("value", [2.0, -3.0])
def test_algebraic_simplification_with_a_symbolic_scalar(value):
    u = function(euclidean_space(), "u")
    for expression, expected in ((u + num(0), value), (num(0) * u, 0), (u / num(1), value)):
        np.testing.assert_allclose(trace(simplify(expression), u)(value), expected)


# test_tensoralgebra.py and test_evaluate.py: library-level tensor compositions.
def test_cross_symmetric_skew_and_diagonal_compositions():
    a, b = [3, 5, 7], [5, -3, 0]
    A, B = table(a), table(b)
    cross = tensor(tuple(A[j] * B[k] - A[k] * B[j] for j, k in ((1, 2), (2, 0), (0, 1))))
    np.testing.assert_array_equal(trace(lower(cross))(), np.cross(a, b))
    vector = table([3, 1])
    np.testing.assert_array_equal(trace(tensor((-vector[1], vector[0])))(), [-1, 3])

    M = table([[2, 3], [4, 5]])
    i, j = index("i"), index("j")
    MT = component_tensor(M[i, j], (j, i))
    diagonal = component_tensor(M[i, i], (i,))
    diag_matrix = component_tensor(diagonal[i] * table([[1, 0], [0, 1]])[i, j], (i, j))
    for expression, expected in (
        ((M + MT) / num(2), [[2, 3.5], [3.5, 5]]),
        ((M - MT) / num(2), [[0, -0.5], [0.5, 0]]),
        (diagonal, [2, 5]),
        (diag_matrix, [[2, 0], [0, 5]]),
        (index_sum(M[i, i], (i,)), 7),
    ):
        np.testing.assert_allclose(trace(lower(expression))(), expected)


def test_symbolic_division_and_real_matrix_comparison():
    domain = euclidean_space((2,))
    x = coordinate(domain)
    for expression, expected in ((x[0] / num(10), 0.2), (num(3.14) / x[0], 1.57)):
        assert isinstance(expression, Division)
        np.testing.assert_allclose(trace(lower(expression), domain)(np.array([2.0, 3.0])), expected)
    matrix = table([[2.0, 1.0], [1.0, 3.0]])
    rotated = lower(matrix @ x)
    predicate = conditional(less_than(rotated[0], num(0.001)), num(1), num(0))
    evaluate = trace(lower(predicate), domain)
    assert evaluate(np.array([-1.0, 1.0])) == 1
    assert evaluate(np.array([1.0, 1.0])) == 0


@pytest.mark.parametrize("dimension", [2, 3, 4])
def test_permutation_tensor_values(dimension):
    perm = permutation_tensor(dimension)
    axes = tuple(index(f"k{axis}") for axis in range(dimension))
    assert perm.value_shape == (dimension,) * dimension
    assert trace(lower(index_sum(perm[axes] * perm[axes], axes)))() == factorial(dimension)
    if dimension == 3:
        numerical = trace(perm)()
        for i, j, k in np.ndindex(3, 3, 3):
            assert numerical[i, j, k] == (j - i) * (k - i) * (k - j) / 2


def test_derivative_rewrite_shares_the_integrand_in_two_integrals():
    u, h = (function(euclidean_space(), label) for label in ("u", "h"))
    shared = directional_derivative(u ** num(2), u, h)
    summed = integral(shared, euclidean_space((1,))) + integral(shared, euclidean_space((2,)))
    differentiated = apply_derivatives(summed)
    left, right = differentiated.first.expression, differentiated.second.expression
    assert left is right
    np.testing.assert_allclose(trace(lower(left), u, h)(3.0, 5.0), 30.0)


@pytest.mark.parametrize("a,b", list(np.ndindex(3, 3)))
def test_segregated_derivative_of_convection_with_nonconstant_directions(a, b):
    domain = euclidean_space((3,))
    u, v = (function(space(name, domain, (3,), "real"), name) for name in ("u", "v"))
    x = coordinate(domain)
    A = np.array([[1.0, 2.0, 0.0], [0.0, 3.0, -1.0], [2.0, 0.0, 1.0]])
    offset = np.array([3.0, 2.0, 1.0])
    point = np.array([0.3, 0.2, 0.1])
    U = table(A.tolist()) @ x + table(offset.tolist())
    e_a, e_b = np.eye(3)[[a, b]]
    dv = num(2) + x[0]
    du = num(1) + x[1]
    convection = (gradient(u, domain) @ u) @ v
    row = directional_derivative(convection, v, v, dv * table(e_a.tolist()))
    block = directional_derivative(row, u, U, du * table(e_b.tolist()))
    u_value = A @ point + offset
    expected = (2 + point[0]) * ((1 + point[1]) * A[a, b] + (a == b) * u_value[1])
    np.testing.assert_allclose(trace(lower(block), domain)(point), expected)
