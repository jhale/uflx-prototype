# SPDX-License-Identifier: MIT
"""Form construction, application and serialisation cases from classic UFL."""

import pickle

import basix
import numpy as np
import pytest

from uflx.algorithms import AlphaHasher, replace
from uflx.arithmetic import absolute, conjugate, num, square_root
from uflx.calculus import curl, directional_derivative, divergence, gradient, integral
from uflx.forms import apply, dual_space, form, function
from uflx.geometry import create_mesh, euclidean_space, pull_back, side_domain, side_map
from uflx.nodes import Zero
from uflx.passes import lower
from uflx.tensors import index, index_sum, transpose
from uflx_basix.cells import create_topology
from uflx_basix.facets import subentity
from uflx_basix.spaces import function_space, tensor_product
from uflx_jax_compiler.interpreter import trace

from .quadrature import integrate_at
from .test_classic_ufl_forms import triangle as triangle


def _element(cell, degree=1, family=basix.ElementFamily.P, discontinuous=False):
    return basix.create_element(
        family, cell, degree, basix.LagrangeVariant.equispaced, discontinuous=discontinuous
    )


def _mesh(cell):
    vertices = basix.geometry(cell)
    ambient = euclidean_space((vertices.shape[1],))
    topology = create_topology(cell)
    x = function(tensor_product(function_space(topology, _element(cell)), ambient), "chart")
    return create_mesh(x, ambient), {x: vertices}


def _space(mesh, degree=1, shape=(), *, family=basix.ElementFamily.P, discontinuous=False):
    space = function_space(mesh, _element(mesh[0].source.cell_type, degree, family, discontinuous))
    return tensor_product(space, euclidean_space(shape)) if shape else space


def _contraction(a, b):
    axes = tuple(index(n) for n in range(len(a.value_shape)))
    return index_sum(a[axes] * b[axes], axes)


def _forms(case, mesh):
    """Build the expression from the matching classic FFC and pickle tests."""
    dim = mesh.dimension
    if case in {"P5tet", "P5tri"}:
        return (_space(mesh, 5),), {}
    if case == "MixedMixedElement":
        P3 = _space(mesh, 3)
        members = function(((P3, P3), (P3, P3)), "mixed")
        (u, v), (p, q) = members
        return (form(integral(u + v + p + q, mesh), (members,)),), {}
    if case in {"MixedPoisson", "Stokes", "VectorLaplaceGradCurl"}:
        if case == "MixedPoisson":
            X, Y = (
                _space(mesh, family=basix.ElementFamily.BDM),
                _space(mesh, 0, discontinuous=True),
            )
        elif case == "Stokes":
            X, Y = _space(mesh, 2, (dim,)), _space(mesh)
        else:
            X, Y = _space(mesh), _space(mesh, family=basix.ElementFamily.N1E)
        u, p = function((X, Y), "trial")
        v, q = function((X, Y), "test")
        if case == "MixedPoisson":
            body = u @ v - divergence(v, mesh) * p + q * divergence(u, mesh)
        elif case == "Stokes":
            body = (
                _contraction(gradient(v, mesh), gradient(u, mesh))
                - divergence(v, mesh) * p
                + q * divergence(u, mesh)
            )
        else:
            body = (
                v * u
                - gradient(v, mesh) @ p
                + q @ gradient(u, mesh)
                + curl(q, mesh) @ curl(p, mesh)
            )
        return (form(integral(body, mesh), ((v, q), (u, p))),), {}

    degree = 3 if case in {"Mass", "Optimization"} else 1
    shape = (
        (dim,) if case in {"Elasticity", "NavierStokes", "NeumannProblem", "PoissonSystem"} else ()
    )
    V = _space(mesh, degree, shape)
    u, v, f = (function(V, label) for label in ("u", "v", "f"))
    grad_u, grad_v = gradient(u, mesh), gradient(v, mesh)
    stiffness = _contraction(grad_u, grad_v)
    mass = _contraction(u, v)
    load = _contraction(v, f)

    def bilinear(body):
        return form(integral(body, mesh), (v, u))

    def linear(body):
        return form(integral(body, mesh), (v,))

    if case == "Constant":
        c = function(euclidean_space(), "c")
        d = function(euclidean_space((dim,)), "d")
        return (bilinear(c * stiffness), linear(d @ grad_v)), {c: 2.0, d: np.arange(1.0, dim + 1)}
    if case == "Elasticity":
        eps_u, eps_v = grad_u + transpose(grad_u), grad_v + transpose(grad_v)
        return (bilinear(num(0.25) * _contraction(eps_v, eps_u)),), {}
    if case == "EnergyNorm":
        grad_f = gradient(f, mesh)
        return (integral(f * f + grad_f @ grad_f, mesh),), {f: np.arange(dim + 1.0)}
    if case == "FunctionOperators":
        g = function(V, "g")
        body = square_root(num(1) / absolute(num(1) / f)) * square_root(g) * stiffness
        body += mass * square_root(f * g) * g
        return (bilinear(body),), {f: np.full(dim + 1, 2.0), g: np.full(dim + 1, 3.0)}
    if case == "Heat":
        k = function(euclidean_space(), "k")
        c = function(V, "c")
        u0 = function(V, "u0")
        return (
            (bilinear(mass + k * c * stiffness), linear(v * u0 + k * v * f)),
            {k: 0.1, c: np.full(dim + 1, 2.0), u0: np.ones(dim + 1), f: np.arange(dim + 1.0)},
        )
    if case == "Mass":
        return (bilinear(mass),), {}
    if case == "NavierStokes":
        velocity = function(V, "velocity")
        dofs = np.tile(np.arange(1.0, dim + 1), (dim + 1, 1))
        return (bilinear(v @ (grad_u @ velocity)),), {velocity: dofs}
    if case == "TensorWeightedPoisson":
        C = function(_space(mesh, 0, (dim, dim), discontinuous=True), "C")
        return (bilinear(grad_v @ (C @ grad_u)),), {C: np.eye(dim)[None, :, :]}
    if case == "NeumannProblem":
        edge = subentity(mesh[0], dimension=dim - 1, local_entity=0)
        boundary = side_domain(create_topology(basix.CellType.interval), edge)
        side = side_map(boundary, edge)
        g = function(V, "g")
        source = integral(load, mesh) + integral(pull_back(_contraction(v, g), side), boundary)
        return (bilinear(stiffness), form(source, (v,))), {
            f: np.ones((3, dim)),
            g: np.ones((3, dim)),
        }
    assert case in {"Optimization", "Poisson", "PoissonSystem"}
    data = np.ones(V.reference_space.num_dofs)
    return (bilinear(stiffness), linear(load)), {f: data}


# Each applicable classic smoke case also exercises its companion pickle test.
@pytest.mark.parametrize(
    "case,cell",
    [
        ("Constant", basix.CellType.triangle),
        ("Elasticity", basix.CellType.tetrahedron),
        ("EnergyNorm", basix.CellType.tetrahedron),
        ("FunctionOperators", basix.CellType.triangle),
        ("Heat", basix.CellType.triangle),
        ("Mass", basix.CellType.tetrahedron),
        ("MixedMixedElement", basix.CellType.triangle),
        ("MixedPoisson", basix.CellType.triangle),
        ("NavierStokes", basix.CellType.tetrahedron),
        ("NeumannProblem", basix.CellType.triangle),
        ("Optimization", basix.CellType.triangle),
        ("P5tet", basix.CellType.tetrahedron),
        ("P5tri", basix.CellType.triangle),
        ("Poisson", basix.CellType.triangle),
        ("PoissonSystem", basix.CellType.triangle),
        ("Stokes", basix.CellType.triangle),
        ("TensorWeightedPoisson", basix.CellType.triangle),
        ("VectorLaplaceGradCurl", basix.CellType.tetrahedron),
    ],
    ids=lambda value: value if isinstance(value, str) else value.name,
)
def test_classic_form_construction_and_pickle(case, cell):
    mesh, geometry = _mesh(cell)
    expressions, bindings = _forms(case, mesh)
    for expression in expressions:
        restored = pickle.loads(pickle.dumps(expression))
        assert restored == expression
        if case in {"P5tet", "P5tri"}:
            assert restored.reference_space.num_dofs == (56 if case == "P5tet" else 21)
            continue
        result = integrate_at(expression, geometry | bindings, degree=6)
        assert np.isfinite(result).all()
        assert np.any(np.abs(result) > 1e-12)
        np.testing.assert_array_equal(integrate_at(restored, geometry | bindings, degree=6), result)


# test_check_arities.py: The same declared slots survive reference and physical operators.
@pytest.mark.parametrize("op", ["grad", "div"])
@pytest.mark.parametrize("reference", [False, True])
def test_complex_form_operators_preserve_declared_slots(op, reference):
    mesh, geometry = _mesh(basix.CellType.triangle)
    domain = mesh[0].source if reference else mesh
    shape = (2,) if op == "div" else ()
    kind = mesh[0].source.cell_type

    def field(name, shape):
        T = mesh.topology if reference else mesh
        V = function_space(T, _element(kind), scalar_type="complex")
        if reference:
            (V,) = V
        if shape:
            V = tensor_product(V, euclidean_space(shape))
        return function(V, name)

    v = field("v", shape)
    operators = {"grad": gradient, "div": divergence}
    value = operators[op](conjugate(v), domain)
    u = field("u", value.value_shape)
    a = form(integral(_contraction(value, u), domain), (conjugate(v), u))
    assert lower(a).argument_spaces == a.argument_spaces
    entries = integrate_at(a, geometry if not reference else {}, degree=2)
    assert np.isfinite(entries).all()
    assert np.any(np.abs(entries) > 1e-12)


# test_duals.py and test_form.py: action and scaling of a supplied functional.
def test_dual_application_differentiation_and_typed_zero():
    V = euclidean_space((2,))
    u, h = function(V, "u"), function(V, "h")
    l = function(dual_space(V), "functional")
    value = apply(num(2) * l, (u,))
    quotient = apply(l / num(2), (u,))
    d = directional_derivative(value, u, h)
    for expr, want in ((value, 14), (quotient, 3.5), (d, 6)):
        np.testing.assert_allclose(
            trace(lower(expr), l, u, h)(lambda x: x[0] + 2 * x[1], [1, 3], [3, 0]), want
        )

    zero = Zero((), (), (V, V), "real")
    assert pickle.loads(pickle.dumps(zero)) == zero
    hasher = AlphaHasher()
    assert hasher.fingerprint(zero) == hasher.fingerprint(pickle.loads(pickle.dumps(zero)))
    assert hasher.fingerprint(zero) != hasher.fingerprint(Zero((), (), (V,), "real"))
    assert trace(lower(apply(zero, (u, h))), u, h)([5, 6], [7, 8]) == 0


# test_algorithms.py::test_adjoint distinguishes the spaces of the two axes.
def test_real_adjoint_swaps_different_element_degrees(triangle):
    mesh, geometry, _ = triangle
    V, W = _space(mesh), _space(mesh, 2)
    v, u = function(W, "v"), function(V, "u")
    body = integral(v * u, mesh)
    a, adjoint = form(body, (v, u)), form(body, (u, v))
    assert a.argument_spaces == adjoint.argument_spaces[::-1]
    matrix = integrate_at(a, geometry, degree=3)
    np.testing.assert_allclose(integrate_at(adjoint, geometry, degree=3), matrix.T)


# test_algorithms.py::test_expand_indices.
def test_laplacian_form_against_basis_second_derivatives(triangle):
    mesh, _, p1 = triangle
    K = mesh[0].source
    p2 = _element(p1.cell_type, 2)
    (V,) = function_space(mesh.topology, p2)
    v, u = function(V, "v"), function(V, "u")
    a = form(integral(divergence(gradient(v, K), K) * u, K), (v, u))
    points, weights = basix.make_quadrature(p1.cell_type, 2)
    tab = p2.tabulate(2, points)[..., 0]
    laplacian = tab[basix.index(2, 0)] + tab[basix.index(0, 2)]
    expected = np.einsum("q,qi,qj->ij", weights, laplacian, tab[0])
    np.testing.assert_allclose(integrate_at(a, {}, degree=2), expected, atol=1e-13)


# test_replace.py::test_replace_preserves_divergence.
@pytest.mark.parametrize("with_derivative", [False, True])
def test_replace_field_in_divergence_with_independent_derivative(with_derivative):
    mesh, geometry = _mesh(basix.CellType.triangle)
    V = _space(mesh, shape=(2,))
    u, w = function(V, "u"), function(V, "w")
    expr = divergence(u, mesh)
    if with_derivative:
        S = euclidean_space()
        f = function(S, "f")
        expr = expr + directional_derivative(f * f, f, num(3), num(0.5))
    expr = integral(replace(expr, {u: w}), mesh)
    vertices = next(iter(geometry.values()))
    expected = (7 + (3 if with_derivative else 0)) / 2
    np.testing.assert_allclose(
        integrate_at(expr, geometry | {w: vertices * [2, 5]}, degree=2), expected
    )


# test_equals.py: construction preserves operand and association order.
def test_structural_equality_preserves_binary_operand_order():
    u, v = (function(euclidean_space(), name) for name in "uv")
    for op in (lambda a, b: a + b, lambda a, b: a * b):
        left = op(op(v, num(2)), u)
        assert left != op(op(num(2), v), u)
        assert left != op(num(2), op(v, u))
        np.testing.assert_allclose(trace(left, u, v)(3, 4), trace(op(num(2), op(v, u)), u, v)(3, 4))


def test_pickle_identity():
    from uflx.tensors import identity

    expression = identity(2)
    restored = pickle.loads(pickle.dumps(expression))
    assert restored == expression
    np.testing.assert_array_equal(trace(restored)(), np.eye(2))


# test_replace.py::test_replace_mixed_element.
def test_replace_mixed_derivative_evaluation_point(triangle):
    mesh, geometry, p1 = triangle
    V = function_space(mesh, p1)
    u, p = state = function((V, V), "state")
    w, r = point = function((V, V), "point")
    v, q = direction = function((V, V), "direction")
    g = gradient(u, mesh)
    energy = integral(g @ g + p * p, mesh)
    derivative = directional_derivative(energy, state, direction)
    replaced = replace(derivative, {u: w, p: r})
    expected = integral(num(2) * (gradient(w, mesh) @ gradient(v, mesh) + r * q), mesh)
    data = geometry | {
        w: np.array([0.3, 0.1, 0.7]),
        r: np.array([0.5, 0.9, 0.2]),
        v: np.array([1.0, 0.9, 0.3]),
        q: np.array([0.4, 0.7, 0.6]),
    }
    assert replaced.point == point
    np.testing.assert_allclose(
        integrate_at(replaced, data, degree=2), integrate_at(expected, data, degree=2)
    )


def test_pickle_facet_form():
    from uflx.calculus import coordinate

    from ..uflx.sides import outward_conormal
    from ..uflx.spaces import space
    from ..uflx_basix.integrals import DIAGONAL, GEOMETRY, D
    from ..uflx_basix.meshes import side_domain, side_map

    interface = side_domain(D, DIAGONAL)
    plus, minus = (side_map(D, interface, side) for side in ("+", "-"))
    V = space("discontinuous", D, scalar_type="real")
    u = function(V, "trial")
    n_plus, n_minus = outward_conormal(plus), outward_conormal(minus)
    jump = pull_back(u, plus) * n_plus + pull_back(u, minus) * n_minus
    g = gradient(u, D)
    avg_grad = (pull_back(g, plus) + pull_back(g, minus)) / num(2)
    expression = integral(num(4) * (jump @ jump) - num(2) * (avg_grad @ jump), interface)
    reference = pickle.loads(pickle.dumps(expression))
    assert reference == expression
    x = coordinate(D)[0]
    bindings = GEOMETRY | {u: {0: x, 1: x + num(1)}}
    for graph in (expression, reference):
        np.testing.assert_allclose(integrate_at(graph, bindings, degree=3), 4 * np.sqrt(2) - 2)
