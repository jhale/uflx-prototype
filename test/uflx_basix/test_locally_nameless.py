# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Check scope instantiation on both sides of Poisson lowering."""

import basix
import pytest

from uflx import scoped
from uflx._src.binding.locally_nameless import abstract
from uflx._src.binding.scope import instantiate
from uflx.binding import alpha_equivalent, replace
from uflx.calculus import gradient, integral
from uflx.forms import form, function, partial
from uflx.passes import lower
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
    s = abstract(f)
    assert alpha_equivalent(s, f)
    result = instantiate(s, (p, q))
    direct = integral(gradient(q, mesh) @ gradient(p, mesh), mesh)
    expected = lower(direct) if lower_first else direct
    assert partial(f, {0: p, 1: q}) is result
    assert alpha_equivalent(result, expected)
    assert alpha_equivalent(lower(result), lower(expected))


def test_binding_coordinates_also_closes_the_dependent_spaces():
    mesh, _, _, body = poisson()
    x = mesh.coordinate_function
    y = function(x.space, "moved")
    f = form(body, (x,))
    closed = abstract(f)
    assert alpha_equivalent(closed, f)
    assert instantiate(closed, (x,)) is abstract(body)
    moved = instantiate(closed, (y,))
    expected = replace(body, {x: y})
    assert partial(f, {0: y}) is moved
    assert alpha_equivalent(moved, expected)
    assert expected.canonical is moved
    assert alpha_equivalent(lower(moved), lower(expected))


def test_scoped_poisson_builder_and_incremental_application():
    mesh, u, v, body = poisson()
    f = scoped.form(
        (v.space, u.space),
        lambda v, u: integral(gradient(u, mesh) @ gradient(v, mesh), mesh),
    )
    assert f.argument_spaces == (v.space, u.space)
    assert f.free_functions == ()
    assert f is form(body, (v, u)).canonical
    p, q = function(v.space, "p"), function(u.space, "q")
    g = partial(f, {0: p})
    assert g.argument_spaces == (u.space,)
    actual = partial(g, {0: q})
    expected = partial(form(body, (v, u)), {0: p, 1: q})
    assert alpha_equivalent(lower(actual), lower(expected))
