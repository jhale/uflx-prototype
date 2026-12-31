# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Physical-cell interpolation and its construction constraints."""

import basix
import numpy as np
import pytest

from uflx import forms, passes
from uflx.algorithms import walk
from uflx.arithmetic import num
from uflx.binding import replace
from uflx.calculus import coordinate, integral
from uflx.forms import form, function, tensor_product, value_space
from uflx.forms import function_space as named_space
from uflx.geometry import coordinate_chart, domain, intrinsic_dimension
from uflx.nodes import Chart, PullBack, PushForward, ReferenceValue
from uflx.tensors import tensor
from uflx_basix.cells import cell
from uflx_basix.discretisation import discretise, tabulate
from uflx_basix.interpolation import Interpolate, interpolate
from uflx_basix.spaces import function_space
from uflx_extensions.quadrature import apply_quadrature, discrete_integral

from .meshes import single_cell_mesh


def test_incompatible_inputs_are_rejected():
    mesh = single_cell_mesh(basix.CellType.triangle)
    K = mesh[0].source
    P1 = basix.create_element(basix.ElementFamily.P, K.cell_type, 1)
    V = function_space(mesh, P1)
    with pytest.raises(ValueError, match="value shape"):
        interpolate(coordinate(mesh), V)
    with pytest.raises(NotImplementedError, match="derivative DOFs"):
        H = function_space(mesh, basix.create_element(basix.ElementFamily.Hermite, K.cell_type, 3))
        interpolate(num(1), H)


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
    V = tensor_product(function_space(mesh, element), value_space(shape))
    x = coordinate(mesh)

    def expression(shape, offset=1):
        if not shape:
            return num(offset) * (num(1) + x[0] ** num(2) + x[intrinsic_dimension(mesh) - 1])
        return tensor(tuple(expression(shape[1:], offset * (i + 1)) for i in range(shape[0])))

    f = expression(V.value_shape)
    result = interpolate(f, V)
    return V, f, result


@interpolation_cases
def test_interpolation_static_type(cell_type, family, degree, shape):
    V, f, result = interpolation_case(cell_type, family, degree, shape)
    assert result.domain == V.domain and result.value_shape == V.value_shape
    assert result.argument_spaces == () and result.scalar_type == f.scalar_type


def test_named_interpolation_uses_independent_points():
    """Nédélec moments sample edge midpoints even with a one-point cell rule."""
    triangle = basix.CellType.triangle
    D = domain("plate", 2, 2)
    R = named_space("R", D, (2,))
    S = named_space("S", D, (2,))
    theta = function(R, "theta")
    projected = interpolate(theta, S)
    assert projected.domain == D and projected.value_shape == (2,)
    a = form(integral(projected[0], D), theta)

    with pytest.raises(ValueError, match="input domain"):
        interpolate(coordinate(domain("other", 2, 2)), S)

    with pytest.raises(ValueError, match="value shape"):
        interpolate(num(1), S)

    P1 = basix.create_element(basix.ElementFamily.P, triangle, 1)
    P2 = basix.create_element(basix.ElementFamily.P, triangle, 2)
    N = basix.create_element(basix.ElementFamily.N1E, triangle, 1)
    plane = value_space((2,))
    x = function(tensor_product(function_space(cell(triangle), P1), plane), "x")
    M = coordinate_chart(x, D)
    Rh = tensor_product(function_space(M, P2), plane)
    with pytest.raises(ValueError, match="interpolation target"):
        replace(a, {D: M, R: Rh})

    a_h = replace(a, {D: M, R: Rh, S: function_space(M, N)})
    a_ref = passes.expand_pull_backs(passes.expand_integrals(a_h))
    local = discretise(a_ref)
    assert not any(
        isinstance(node, Interpolate | PushForward | ReferenceValue)
        or (isinstance(node, PullBack) and isinstance(node.map, Chart))
        for node in walk(local)
    )

    rule = basix.make_quadrature(triangle, 1)
    W_star = forms.dual_space(forms.function_space("W", x.domain, ()))
    sampled = apply_quadrature(local, discrete_integral(W_star, rule))
    blocks, tables = tabulate(sampled)
    assert blocks[sampled.bound()].value_shape == (P2.dim, 2)

    # Evaluate the input at edge midpoints and the interpolant at the cell quadrature point.
    for expected in (P2.tabulate(0, N.points), N.tabulate(0, rule[0])):
        (values,) = (t.values for t in tables.values() if t.value_shape == expected.shape)
        np.testing.assert_allclose(values, expected, atol=1e-14)
