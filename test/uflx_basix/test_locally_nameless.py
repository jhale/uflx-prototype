# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Check scope instantiation on both sides of Poisson lowering."""

import basix
import pytest

from uflx._src.binding.scope import instantiate
from uflx.binding import replace
from uflx.calculus import gradient, reference_integral
from uflx.forms import apply, operator, variable
from uflx.passes import expand_applications, lower
from uflx_basix.spaces import function_space

from .meshes import single_cell_mesh


def poisson():
    triangle = basix.CellType.triangle
    mesh = single_cell_mesh(triangle)
    V = function_space(mesh.target, basix.create_element(basix.ElementFamily.P, triangle, 2))
    u, v = variable("u", V), variable("v", V)
    body = reference_integral(gradient(u, mesh.target) @ gradient(v, mesh.target), mesh)
    return mesh, u, v, body


@pytest.mark.parametrize("lower_first", [False, True])
def test_stiffness_form(lower_first):
    mesh, u, v, body = poisson()
    f = operator(lower(body) if lower_first else body, v, u)
    p, q = variable("p", v.space), variable("q", u.space)
    result = instantiate(f, (p, q))
    direct = reference_integral(gradient(q, mesh.target) @ gradient(p, mesh.target), mesh)
    expected = lower(direct) if lower_first else direct
    assert expand_applications(apply(f, p, q)) is result
    assert result is expected
    assert lower(result) is lower(expected)


def test_binding_coordinates_also_closes_the_dependent_spaces():
    mesh, _, _, body = poisson()
    x = mesh.expression
    y = variable("moved", x.space)
    f = operator(body, x)
    assert instantiate(f, (x,)) is body
    moved = instantiate(f, (y,))
    expected = replace(body, {x: y})
    assert expand_applications(apply(f, y)) is moved
    assert moved is expected
    assert lower(moved) is lower(expected)


def test_poisson_form_and_incremental_application():
    mesh, u, v, body = poisson()
    f = operator(body, v, u)
    assert f.argument_spaces == (v.space, u.space)
    assert f.free_variables == (mesh.expression,)
    p, q = variable("p", v.space), variable("q", u.space)
    g = expand_applications(apply(f, p))
    assert g.argument_spaces == (u.space,)
    actual = expand_applications(apply(g, q))
    expected = expand_applications(apply(f, p, q))
    assert lower(actual) is lower(expected)
