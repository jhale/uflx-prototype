# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Physical-cell interpolation and its construction constraints."""

import basix
import numpy as np
import pytest

from uflx import forms, geometry, nodes, optimisation, passes, spaces
from uflx.algorithms import walk
from uflx.arithmetic import num
from uflx.binding import replace
from uflx.calculus import coordinate, integral
from uflx.domains import disjoint_union, domain
from uflx.forms import operator, variable
from uflx.geometry import intrinsic_dimension, parametrisation
from uflx.spaces import euclidean_space, tensor_product_space
from uflx.spaces import function_space as named_space
from uflx.tensors import tensor
from uflx_basix import interpolation, sampling
from uflx_basix.cells import cell
from uflx_basix.discretisation import discretise
from uflx_basix.spaces import cell_space, function_space
from uflx_extensions.quadrature import apply_quadrature, discrete_integral

from .meshes import single_cell_mesh


def test_incompatible_inputs_are_rejected():
    mesh = single_cell_mesh(basix.CellType.triangle)
    K = mesh[0].source
    P1 = basix.create_element(basix.ElementFamily.P, K.cell_type, 1)
    V = function_space(mesh.target, P1)

    with pytest.raises(TypeError, match="mapped Basix"):
        interpolation.operator(V, named_space("S", mesh.target, euclidean_space()), mesh[0])

    with pytest.raises(ValueError, match="input domain"):
        interpolation.operator(
            named_space("R", domain("other", 2, spaces.euclidean_space(2)), euclidean_space()),
            V,
            mesh[0],
        )

    with pytest.raises(ValueError, match="value shape"):
        interpolation.operator(named_space("R", mesh.target, euclidean_space(2)), V, mesh[0])

    with pytest.raises(NotImplementedError, match="derivative DOFs"):
        H = function_space(
            mesh.target, basix.create_element(basix.ElementFamily.Hermite, K.cell_type, 3)
        )
        interpolation.operator(V, H, mesh[0])


interpolation_cases = pytest.mark.parametrize(
    "cell_type,family,degree,shape",
    [
        (basix.CellType.interval, basix.ElementFamily.P, 2, ()),
        (basix.CellType.pyramid, basix.ElementFamily.P, 1, ()),
        (basix.CellType.triangle, basix.ElementFamily.P, 2, (2, 2)),
        (basix.CellType.triangle, basix.ElementFamily.N1E, 1, ()),
        (basix.CellType.triangle, basix.ElementFamily.N1E, 2, ()),
        (basix.CellType.triangle, basix.ElementFamily.RT, 2, ()),
        (basix.CellType.quadrilateral, basix.ElementFamily.P, 2, ()),
        (basix.CellType.tetrahedron, basix.ElementFamily.N1E, 1, ()),
        (basix.CellType.hexahedron, basix.ElementFamily.P, 1, ()),
    ],
)


def interpolation_case(cell_type, family, degree, shape):
    mesh = single_cell_mesh(cell_type)
    element = basix.create_element(family, cell_type, degree)
    V = tensor_product_space(function_space(mesh.target, element), euclidean_space(*shape))
    x = coordinate(mesh.target)

    def expression(shape, offset=1):
        if not shape:
            return num(offset) * (num(1) + x[0] ** num(2) + x[intrinsic_dimension(mesh.target) - 1])
        return tensor(tuple(expression(shape[1:], offset * (i + 1)) for i in range(shape[0])))

    f = expression(V.value_shape)
    R = named_space("R", mesh.target, euclidean_space(*V.value_shape))
    I = interpolation.operator(R, V, mesh[0])
    assert isinstance(I, nodes.Operator)
    assert I.argument_spaces == (R,)
    optimisation.check_multilinear(I)
    result = forms.apply(I, f)
    return V, f, result


@interpolation_cases
def test_interpolation_static_type(cell_type, family, degree, shape):
    V, f, result = interpolation_case(cell_type, family, degree, shape)
    assert result.domain == V.domain and result.value_shape == V.value_shape
    assert result.argument_spaces == () and result.scalar_type == f.scalar_type


def test_named_interpolation_uses_independent_points():
    """Nédélec moments sample edge midpoints even with a one-point cell rule."""
    triangle = basix.CellType.triangle
    D = domain("plate", 2, spaces.euclidean_space(2))
    R = named_space("R", D, euclidean_space(2))
    S = named_space("S", D, euclidean_space(2))
    theta = variable("theta", R)
    I = variable("I", spaces.linear_map_space(R, S))
    projected = forms.apply(I, theta)
    assert projected.domain == D and projected.value_shape == (2,)
    a = operator(integral(projected[0], D), theta)

    with pytest.raises(ValueError, match="domain"):
        forms.apply(I, coordinate(domain("other", 2, spaces.euclidean_space(2))))

    with pytest.raises(ValueError, match="value shape"):
        forms.apply(I, num(1))

    P1 = basix.create_element(basix.ElementFamily.P, triangle, 1)
    P2 = basix.create_element(basix.ElementFamily.P, triangle, 2)
    N = basix.create_element(basix.ElementFamily.N1E, triangle, 1)
    plane = euclidean_space(2)
    x = variable("x", tensor_product_space(function_space(cell(triangle), P1), plane))
    M = parametrisation(x, D)
    Rh = tensor_product_space(function_space(M.target, P2), plane)
    Ih = interpolation.operator(Rh, function_space(M.target, N), M[0])

    a_h = replace(a, {R: Rh, I: Ih})
    assert I not in a_h.free_variables
    a_ref = passes.expand_pull_backs(
        geometry.change_variables(forms.compose(a_h, spaces.expansion(Rh)), x)
    )
    local = discretise(a_ref)
    assert not any(
        isinstance(node, nodes.Application)
        or (isinstance(node, nodes.PullBack) and isinstance(node.map, nodes.InverseMap))
        for node in walk(local)
    )

    rule = basix.make_quadrature(triangle, 1)
    W_star = spaces.dual_space(spaces.function_space("W", x.domain, spaces.euclidean_space()))
    sampled = apply_quadrature(local, discrete_integral(W_star, rule))
    evaluated, tables = sampling.sample(sampled)
    blocks = optimisation.extract_blocks(evaluated)
    assert blocks[evaluated.bound()].value_shape == (P2.dim, 2)

    # Evaluate the input at edge midpoints and the interpolant at the cell quadrature point.
    for expected in (P2.tabulate(0, N.points), N.tabulate(0, rule[0])):
        (values,) = (t.values for t in tables.values() if t.value_shape == expected.shape)
        np.testing.assert_allclose(values, expected, atol=1e-14)


def test_interpolation_of_ambient_coordinates():
    M = single_cell_mesh(basix.CellType.triangle)
    P1 = basix.create_element(basix.ElementFamily.P, M.source.cell_type, 1)
    V = function_space(M.target, P1)
    ambient = geometry.ambient_domain(M.target)
    W = named_space("W", ambient, euclidean_space())
    R = named_space("R", M.target, euclidean_space())

    def local(source):
        I = interpolation.operator(source, V, M[0])
        f = coordinate(source.domain)[0]
        return optimisation.lower_optimised(geometry.pull_back(forms.apply(I, f), M[0]))

    assert local(W) == local(R)


def test_interpolation_uses_the_element_of_each_cell():
    K = cell(basix.CellType.triangle)
    T = disjoint_union(K, K)
    P1 = basix.create_element(basix.ElementFamily.P, K.cell_type, 1)
    P2 = basix.create_element(basix.ElementFamily.P, K.cell_type, 2)
    X = tensor_product_space(function_space(T, P1, P1), euclidean_space(2))
    M = parametrisation(variable("x", X))
    R = named_space("R", M.target, euclidean_space())
    V = function_space(M.target, P1, P2)
    with pytest.raises(ValueError, match="Select a cell"):
        interpolation.operator(R, V, M[0])

    for parent, element in zip(M, (P1, P2), strict=True):
        local = parametrisation(geometry.cell_coordinates(parent))
        source = named_space("R", local.target, euclidean_space())
        target = cell_space(V, parent.slot)
        assert target == function_space(local.target, element)
        I = interpolation.operator(source, target, local[0])
        projected = forms.apply(I, coordinate(local.target)[0] ** num(2))
        expression = optimisation.lower_optimised(geometry.pull_back(projected, local[0]))
        (basis,) = (f for f in forms.operator(expression).free_variables if f.domain == K)
        assert basis.value_shape == (element.dim,)
