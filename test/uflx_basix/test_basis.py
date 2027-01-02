# SPDX-License-Identifier: MIT
"""Local coefficient-to-field forms."""

import basix
import numpy as np
import pytest

import uflx_extensions.literals as literals
import uflx_extensions.quadrature as quadrature
from uflx import (
    analysis,
    binding,
    calculus,
    domains,
    forms,
    geometry,
    optimisation,
    passes,
    spaces,
    tensors,
)
from uflx.calculus import reference_integral
from uflx.geometry import parametrisation
from uflx_basix import cells, discretisation, sampling
from uflx_basix import spaces as basix_spaces


@pytest.mark.parametrize(
    "family, degree, shape",
    [
        (basix.ElementFamily.P, 2, ()),
        (basix.ElementFamily.P, 1, (2, 2)),
        (basix.ElementFamily.RT, 1, ()),
        (basix.ElementFamily.N1E, 1, ()),
        (basix.ElementFamily.Regge, 1, ()),
    ],
)
def test_basis_agrees_with_discretisation(family, degree, shape):
    K = cells.cell(basix.CellType.triangle)
    P1 = basix.create_element(basix.ElementFamily.P, K.cell_type, 1)
    X = spaces.tensor_product_space(basix_spaces.function_space(K, P1), spaces.euclidean_space(2))
    x = forms.variable("x", X)
    coordinates = forms.apply(basix_spaces.basis(X), discretisation.dofs(x))
    element = basix.create_element(family, K.cell_type, degree)

    for domain in (K, parametrisation(x).target):
        V = spaces.tensor_product_space(
            basix_spaces.function_space(domain, element), spaces.euclidean_space(*shape)
        )
        B = basix_spaces.basis(V)
        assert B.domain == domain
        assert B.value_shape == V.value_shape
        assert B.argument_spaces == (spaces.euclidean_space(element.dim, *shape),)

        v = forms.variable("v", V)
        d = forms.variable("d", B.argument_spaces[0])
        a = forms.operator(calculus.integral(v, domain), v)
        if domain is not K:
            a = geometry.change_variables(a, x)
            a_ref = forms.compose(a, spaces.expansion(V))
        else:
            a_ref = a
        expected = discretisation.discretise(passes.lower(a_ref))

        local = forms.operator(forms.apply(a, forms.apply(B, d)), d)
        expanded = binding.replace(local, {x: coordinates})
        assert optimisation.lower_optimised(expanded) == optimisation.optimise(expected)


@pytest.fixture
def quadratic_triangle():
    K = cells.cell(basix.CellType.triangle)
    P2 = basix.create_element(basix.ElementFamily.P, K.cell_type, 2)
    X = spaces.tensor_product_space(basix_spaces.function_space(K, P2), spaces.euclidean_space(2))
    x = forms.variable("x", X)
    return K, P2, parametrisation(x)


def test_hermite_chain_rule(quadratic_triangle):
    """The pull-back gradient in direction b is the physical gradient dotted with J[:, b]."""
    K, _, M = quadratic_triangle
    element = basix.create_element(basix.ElementFamily.Hermite, K.cell_type, 3)
    H = basix_spaces.function_space(M.target, element)
    d = forms.variable("d", spaces.euclidean_space(10))
    u = forms.apply(basix_spaces.basis(H, cell=M[0]), d)

    # Each vertex contributes a value and two derivatives, followed by the interior value.
    R = literals.array(np.eye(10)[[1, 2, 4, 5, 7, 8]].reshape(3, 2, 10))
    values = literals.array([1, 0, 0, 1, 0, 0, 1, 0, 0, 1])
    i, j, k, a, b = map(tensors.index, "ijkab")
    J = quadrature.evaluate_at_points(geometry.jacobian(M), basix.geometry(K.cell_type), i)
    physical = tensors.index_sum(R[i, a, k] * d[k], k)
    reference = tensors.index_sum(J[a, b] * physical, a)
    derivatives = tensors.index_sum(tensors.index_sum(R[i, b, j] * reference, b), i)
    coefficients = tensors.component_tensor(values[j] * d[j] + derivatives, j)
    H_ref, _ = spaces.transport(H)
    expected = forms.apply(basix_spaces.basis(H_ref), coefficients)
    assert optimisation.lower_optimised(
        geometry.pull_back(u, M[0])
    ) == optimisation.lower_optimised(expected)


@pytest.mark.parametrize("discontinuous", [False, True])
def test_hermite_samples_geometry_at_vertices(quadratic_triangle, discontinuous):
    K, P2, M = quadratic_triangle
    element = basix.create_element(
        basix.ElementFamily.Hermite, K.cell_type, 3, discontinuous=discontinuous
    )
    H = basix_spaces.function_space(M.target, element)
    B = basix_spaces.basis(H, cell=M[0])
    assert B.argument_spaces == (spaces.euclidean_space(10),)
    d = forms.variable("d", B.argument_spaces[0])
    u = forms.apply(B, d)
    local = optimisation.lower_optimised(forms.operator(reference_integral(u, M), d))

    W = spaces.function_space("W", K, spaces.euclidean_space())
    points, weights = basix.make_quadrature(K.cell_type, 1)
    Q = quadrature.discrete_integral(spaces.dual_space(W), (points, weights))
    sampled = quadrature.apply_quadrature(local, Q)
    evaluated, tables = sampling.sample(sampled)
    blocks = analysis.extract_blocks(evaluated)
    assert blocks[evaluated.bound()].value_shape == (10,)

    # Even a one-point rule needs all three vertex Jacobians on a curved cell.
    for expected in (
        P2.tabulate(1, basix.geometry(K.cell_type)),
        P2.tabulate(1, points),
        element.tabulate(0, points),
    ):
        (values,) = (t.values for t in tables.values() if t.value_shape == expected.shape)
        np.testing.assert_allclose(values, expected, atol=1e-14)

    v = forms.variable("v", H)
    a = forms.operator(reference_integral(v, M), v)
    reference = discretisation.discretise(
        passes.lower(forms.compose(a, basix_spaces.basis(H, cell=M[0])))
    )
    coordinates = forms.apply(
        basix_spaces.basis(M.expression.space), discretisation.dofs(M.expression)
    )
    explicit = binding.replace(local, {M.expression: coordinates})
    assert optimisation.lower_optimised(explicit) == optimisation.optimise(reference)
    assert tuple(f for f in reference.free_variables if f.domain is None) == (
        discretisation.dofs(M.expression),
    )


def test_hermite_quadrature_before_discretisation(quadratic_triangle):
    K, _, M = quadratic_triangle
    element = basix.create_element(basix.ElementFamily.Hermite, K.cell_type, 3)
    v = forms.variable("v", basix_spaces.function_space(M.target, element))
    a = forms.operator(reference_integral(v, M), v)
    W = spaces.function_space("W", K, spaces.euclidean_space())
    Q = quadrature.discrete_integral(spaces.dual_space(W), basix.make_quadrature(K.cell_type, 1))

    a = forms.compose(a, basix_spaces.basis(v.space, cell=M[0]))

    # Expanding the Hermite basis introduces coordinate reads at the vertices,
    # in addition to the Jacobian already sampled at the quadrature point.
    sampled = quadrature.apply_quadrature(passes.lower(a), Q)
    local = discretisation.discretise(sampled)
    assert tuple(f for f in local.free_variables if f.domain is None) == (
        discretisation.dofs(M.expression),
    )

    expected = quadrature.apply_quadrature(discretisation.discretise(passes.lower(a)), Q)
    evaluated, tables = sampling.sample(expected)
    blocks = analysis.extract_blocks(evaluated)
    load = binding.value_substitution(tables)(blocks[evaluated.bound()])
    for f in (sampled, local):
        evaluated, tables = sampling.sample(f)
        blocks = analysis.extract_blocks(evaluated)
        assert binding.value_substitution(tables)(blocks[evaluated.bound()]) == load


def test_basis_restricts_to_the_selected_cell():
    triangle = basix.CellType.triangle
    P1 = basix.create_element(basix.ElementFamily.P, triangle, 1)
    K = cells.cell(triangle)
    topology = domains.disjoint_union(K, K)
    P2 = basix.create_element(basix.ElementFamily.P, triangle, 2)
    V = basix_spaces.function_space(topology, P1, P2)
    u = forms.variable("u", V)
    with pytest.raises(ValueError, match="Select a cell"):
        basix_spaces.basis(V)

    with pytest.raises(ValueError, match="Select a cell"):
        discretisation.discretise(forms.operator(u))

    for i, field in enumerate(basix_spaces.cell_fields(u)):
        restricted = geometry.pull_back(u, topology[i])
        local = forms.apply(
            basix_spaces.basis(basix_spaces.cell_space(V, i)), discretisation.dofs(field)
        )
        actual = discretisation.discretise(forms.operator(restricted))
        assert optimisation.optimise(actual.opened.body) == optimisation.lower_optimised(local)


def test_only_derivative_dofs_require_geometry_before_expanding_the_basis():
    triangle = basix.CellType.triangle
    P1 = basix.create_element(basix.ElementFamily.P, triangle, 1)
    D = domains.domain("D", 2, spaces.euclidean_space(2))
    V = basix_spaces.function_space(D, P1)
    assert basix_spaces.basis(V).domain == D

    hermite = basix.create_element(basix.ElementFamily.Hermite, triangle, 3)
    with pytest.raises(ValueError, match="physical cell"):
        basix_spaces.basis(basix_spaces.function_space(D, hermite))

    K = cells.cell(triangle)
    X = spaces.tensor_product_space(basix_spaces.function_space(K, P1), spaces.euclidean_space(3))
    surface = parametrisation(forms.variable("x", X))
    with pytest.raises(NotImplementedError, match="planar Hermite triangle"):
        basix_spaces.function_space(surface.target, hermite)


def test_chained_expansion_transforms_hermite_dofs_once(quadratic_triangle):
    K, _, M = quadratic_triangle
    element = basix.create_element(basix.ElementFamily.Hermite, K.cell_type, 3)
    H = basix_spaces.function_space(M.target, element)
    h = forms.variable("h", H)
    scale = forms.operator(-h, h)
    V = spaces.image(scale)
    v = forms.variable("v", V)

    assert discretisation.dofs(v).value_shape == (10,)
    assert basix_spaces.basis(V, cell=M[0]) == forms.compose(
        scale, basix_spaces.basis(H, cell=M[0])
    )


def test_conjugate_field_keeps_its_coefficient_space(quadratic_triangle):
    K, P2, _ = quadratic_triangle
    V = basix_spaces.function_space(K, P2, scalar_type="complex")
    u = forms.variable("u", spaces.conjugate_space(V))
    assert discretisation.dofs(u).space == spaces.euclidean_space(6, scalar_type="complex")
