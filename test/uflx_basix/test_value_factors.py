# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT


import basix
import pytest

from uflx.calculus import integral
from uflx.forms import operator, variable
from uflx.spaces import euclidean_space, tensor_product_space, transport
from uflx_basix.cells import cell
from uflx_basix.discretisation import discretise, dofs
from uflx_basix.spaces import elements, function_space
from uflx_extensions.runtime_arrays import runtime_extent

from .meshes import single_cell_mesh


def test_value_factors_are_independent_of_element():
    triangle = basix.CellType.triangle
    T = cell(triangle)
    scalar = function_space(T, basix.create_element(basix.ElementFamily.P, triangle, 1))
    with pytest.raises(ValueError, match="numerical"):
        function_space(T, elements(scalar)[0], scalar_type="boolean")
    for n in (0, runtime_extent("n"), 3):
        value = euclidean_space(n)
        assert tensor_product_space(scalar, value).factors == (scalar, value)
    rt = function_space(T, basix.create_element(basix.ElementFamily.RT, triangle, 1))
    space = tensor_product_space(rt, euclidean_space(2))
    assert space.domain == T
    assert space.value_shape == (2, 2)


def test_mapped_tensor_survives_scalar_extension():
    mesh = single_cell_mesh(basix.CellType.triangle)
    p1 = basix.create_element(basix.ElementFamily.P, basix.CellType.triangle, 1)
    field = tensor_product_space(function_space(mesh.target, p1), euclidean_space(3, 3))
    complex_scalars = euclidean_space(scalar_type="complex")
    promoted = tensor_product_space(field, complex_scalars)
    reference, law = transport(field)
    extended, extended_law = transport(promoted)
    assert promoted.domain is mesh.target and extended_law == law
    assert promoted.scalar_type == "complex"
    assert promoted.value_shape == (3, 3)
    assert extended.factors == (reference, complex_scalars)


def test_vector_basis_preserves_product_order():
    triangle = cell(basix.CellType.triangle)
    interval = cell(basix.CellType.interval)
    rt = function_space(
        triangle, basix.create_element(basix.ElementFamily.RT, triangle.cell_type, 1)
    )
    p = function_space(interval, basix.create_element(basix.ElementFamily.P, interval.cell_type, 1))

    for factors, shape in [((rt, p), (3, 2)), ((p, rt), (2, 3))]:
        V = tensor_product_space(*factors)
        u, v = variable("u", V), variable("v", V)
        mass = operator(integral(v @ u, V.domain), v, u)
        local = discretise(mass)
        assert [arg.value_shape for arg in local.bound()] == [shape, shape]

    for other in (rt, euclidean_space(2)):
        with pytest.raises(ValueError, match="at most one non-scalar factor"):
            dofs(variable("w", tensor_product_space(rt, other)))
