# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Check scope instantiation on both sides of Poisson lowering."""

import basix
import pytest

from uflx import scoped
from uflx._src.binding.scope import instantiate
from uflx.binding import replace
from uflx.calculus import gradient, integral
from uflx.forms import form, function, partial
from uflx.passes import expand_applications, lower
from uflx_basix.spaces import function_space

from .meshes import single_cell_mesh


def poisson():
    triangle = basix.CellType.triangle
    mesh = single_cell_mesh(triangle)
    V = function_space(mesh, basix.create_element(basix.ElementFamily.P, triangle, 2))
    u, v = function(V, "u"), function(V, "v")
    body = integral(gradient(u, mesh) @ gradient(v, mesh), mesh)
    return mesh, u, v, body


@pytest.mark.parametrize("lower_first", [False, True])
def test_stiffness_form(lower_first):
    mesh, u, v, body = poisson()
    f = form(lower(body) if lower_first else body, (v, u))
    p, q = function(v.space, "p"), function(u.space, "q")
    result = instantiate(f, (p, q))
    direct = integral(gradient(q, mesh) @ gradient(p, mesh), mesh)
    expected = lower(direct) if lower_first else direct
    assert expand_applications(partial(f, p, q)) is result
    assert result is expected
    assert lower(result) is lower(expected)


def test_binding_coordinates_also_closes_the_dependent_spaces():
    mesh, _, _, body = poisson()
    x = mesh.coordinate_function
    y = function(x.space, "moved")
    f = form(body, (x,))
    assert instantiate(f, (x,)) is body
    moved = instantiate(f, (y,))
    expected = replace(body, {x: y})
    assert expand_applications(partial(f, y)) is moved
    assert moved is expected
    assert lower(moved) is lower(expected)


def test_scoped_poisson_builder_and_incremental_application():
    mesh, u, v, body = poisson()
    f = scoped.form(
        (v.space, u.space),
        lambda v, u: integral(gradient(u, mesh) @ gradient(v, mesh), mesh),
    )
    assert f.argument_spaces == (v.space, u.space)
    assert f.free_functions == ()
    assert f is form(body, (v, u))
    p, q = function(v.space, "p"), function(u.space, "q")
    g = expand_applications(partial(f, p))
    assert g.argument_spaces == (u.space,)
    actual = expand_applications(partial(g, q))
    expected = expand_applications(partial(form(body, (v, u)), p, q))
    assert lower(actual) is lower(expected)
