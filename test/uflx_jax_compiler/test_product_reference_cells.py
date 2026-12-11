# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

import basix
import numpy as np
import pytest

from uflx.arithmetic import num
from uflx.calculus import coordinate, curl, divergence, integral
from uflx.forms import form, function, tensor_product
from uflx.geometry import (
    create_mesh,
    domain_map,
    euclidean_space,
    pull_back,
    push_forward,
    transformation_law,
)
from uflx.passes import lower
from uflx.tensors import tensor
from uflx_basix.cells import BasixCell, cell, create_topology
from uflx_basix.spaces import function_space
from uflx_extensions.quadrature import apply_quadrature
from uflx_jax_compiler.interpreter import trace


@pytest.mark.parametrize(
    ("kind", "factors"),
    [
        (basix.CellType.quadrilateral, (basix.CellType.interval,) * 2),
        (basix.CellType.hexahedron, (basix.CellType.interval,) * 3),
        (basix.CellType.prism, (basix.CellType.triangle, basix.CellType.interval)),
    ],
)
def test_product_coordinates_at_native_vertices(kind, factors):
    K = cell(kind)
    assert K.factors == tuple(cell(t) for t in factors)
    assert cell(K.factors) is K
    with pytest.raises(ValueError, match="ordered factors"):
        BasixCell(kind.value, ())
    chart = domain_map(K, coordinate(K), K.factors)
    # Each position has its own coordinate even when factors compare equal.
    spaces = tuple(
        function_space(factor, basix.create_element(basix.ElementFamily.P, factor.cell_type, 1))
        for factor in K.factors
    )
    u = function(tensor_product(*spaces), "u")
    read = trace(lower(pull_back(u, chart)), K, u)
    shape = tuple(space.num_dofs for space in spaces)
    coefficients = np.arange(np.prod(shape)).reshape(shape)
    for vertex, point in enumerate(basix.geometry(kind)):
        # Basix numbers product vertices with the first factor varying fastest.
        expected = coefficients[np.unravel_index(vertex, shape, order="F")]
        assert read(point, coefficients) == pytest.approx(expected)


@pytest.mark.parametrize("hdiv", [True, False], ids=["RT", "Nedelec"])
def test_piola_on_factorised_quad(hdiv):
    I = basix.CellType.interval
    Ix, Iy = cell(I, label="x"), cell(I, label="y")
    quad = cell((Ix, Iy))
    T = create_topology(quad)
    Q1 = basix.create_element(basix.ElementFamily.P, quad.cell_type, 1)
    plane = euclidean_space((2,))
    x = function(tensor_product(function_space(T, Q1), plane), "x")
    mesh = create_mesh(x, plane)

    C = basix.create_element(basix.ElementFamily.P, I, 1)
    D = basix.create_element(basix.ElementFamily.P, I, 0, discontinuous=True)
    first, second = (C, D) if hdiv else (D, C)
    Vx = tensor_product(function_space(Ix, first), function_space(Iy, second))
    Vy = tensor_product(function_space(Ix, second), function_space(Iy, first))
    ux, uy = function(Vx, "ux"), function(Vy, "uy")
    vx, vy = function(Vx, "vx"), function(Vy, "vy")
    law = (
        transformation_law(("contravariant",), 1) if hdiv else transformation_law(("covariant",), 0)
    )
    u = push_forward(tensor((ux, uy)), mesh, law)
    v = push_forward(tensor((vx, vy)), mesh, law)
    J = np.array([[2.0, 0.4], [0.3, 1.5]])
    det = np.linalg.det(J)
    piola = J / det if hdiv else np.linalg.inv(J).T
    vertices = basix.geometry(quad.cell_type) @ J.T
    point = np.array([0.25, 0.75])
    coeffs = np.array([1.0, 2.0, 3.0, 5.0])

    def basis(point):
        r, s = point if hdiv else point[::-1]
        return piola @ np.array([[1 - r, r, 0, 0], [0, 0, 1 - s, s]])

    def sample(field):
        read = trace(lower(pull_back(field, mesh[0])), x, ux, uy, quad)
        return read(vertices, coeffs[:2], coeffs[2:], point)

    xi = coordinate(quad)
    r, s = (xi[0], xi[1]) if hdiv else (xi[1], xi[0])
    native = push_forward(tensor((num(1) + r, num(3) + num(2) * s)), mesh, law)
    for field in (u, native):
        np.testing.assert_allclose(sample(field), basis(point) @ coeffs)
        derivative = divergence(field, mesh) if hdiv else curl(field, mesh)
        np.testing.assert_allclose(sample(derivative), (3.0 if hdiv else 1.0) / det)
    points, weights = basix.make_quadrature(quad.cell_type, 2)
    a = apply_quadrature(lower(integral(v @ u, mesh)), points, weights)
    mass = trace(form(a, ((vx, vy), (ux, uy))), x)(vertices)
    expected = sum(w * det * (basis(p).T @ basis(p)) for p, w in zip(points, weights, strict=True))
    np.testing.assert_allclose(mass, expected, atol=1e-12)

    swapped = function(tensor_product(function_space(Iy, C), function_space(Ix, D)), "swapped")
    with pytest.raises(ValueError, match="target differs"):
        push_forward(tensor((swapped, swapped)), mesh, law)


def test_reference_field_must_fit_every_cell():
    quad = cell(basix.CellType.quadrilateral)
    tri = cell(basix.CellType.triangle)
    plane = euclidean_space((2,))
    law = transformation_law((), 0)
    for cells in ((quad, quad), (quad, tri)):
        T = create_topology(*cells)
        elements = tuple(basix.create_element(basix.ElementFamily.P, K.cell_type, 1) for K in cells)
        x = function(tensor_product(function_space(T, *elements), plane), "x")
        mesh = create_mesh(x, plane)
        if cells == (quad, quad):
            field = push_forward(coordinate(quad), mesh, law)
            for mapping in mesh:
                assert lower(pull_back(field, mapping)) is coordinate(quad)
        else:
            with pytest.raises(ValueError, match="target differs"):
                push_forward(coordinate(quad), mesh, law)
