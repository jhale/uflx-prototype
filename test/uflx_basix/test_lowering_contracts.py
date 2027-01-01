# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Diagnostic contracts are read-only checks, independent of lowering recipes."""

from uflx._src.passes.contracts import core_normal_form, derivatives_expanded
from uflx.arithmetic import num
from uflx.calculus import directional_derivative, integral, reference_integral
from uflx.forms import variable
from uflx.spaces import euclidean_space

from ..uflx.library import runtime_array
from ..uflx.spaces import space


def test_later_compiler_capabilities_are_not_checked():
    # An abstract coordinate-domain integral need not have a Basix quadrature rule.
    e = integral(num(1), euclidean_space(2))
    assert not core_normal_form(e)
    assert not core_normal_form(runtime_array("external-data", (2,)))


def test_field_and_integral_are_independent_of_the_coordinate_derivative():
    import basix

    from uflx.geometry import parametrisation
    from uflx_basix.cells import cell

    from .meshes import square

    D = square(cell(basix.CellType.triangle))[0]
    q = variable("q", space("coordinates", D.source, value_shape=(2,), scalar_type="real"))
    coordinates = directional_derivative(q, q, q, at=D.expression)
    geometry = parametrisation(coordinates)
    u = variable("u", space("geometry-contract", geometry.target))
    assert not derivatives_expanded(u)
    assert not core_normal_form(u)
    assert derivatives_expanded(coordinates)
    e = integral(u, geometry.target)
    assert not derivatives_expanded(e)
    assert core_normal_form(e) == ()
    assert derivatives_expanded(reference_integral(u, geometry))
