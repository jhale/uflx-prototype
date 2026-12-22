# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Use experimental scopes on both sides of Poisson lowering."""

import basix
import pytest

from uflx._src.binding.locally_nameless import abstract, instantiate, materialise
from uflx.binding import alpha_equivalent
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
    _, u, v, body = poisson()
    f = form(lower(body) if lower_first else body, (v, u))
    p, q = function(v.space, "p"), function(u.space, "q")
    s = abstract(f)
    assert alpha_equivalent(materialise(s), f)
    result = materialise(instantiate(s, (p, q)))
    expected = partial(f, {v: p, u: q})
    assert alpha_equivalent(result, expected)
    assert alpha_equivalent(lower(result), lower(expected))


def test_mesh_coordinate_binding_requires_dependent_spaces():
    mesh, _, _, body = poisson()
    with pytest.raises(NotImplementedError, match="dependent metadata"):
        abstract(form(body, (mesh.coordinate_function,)))


def test_scoped_poisson_builder_and_incremental_application():
    from uflx import scoped

    mesh, u, v, body = poisson()
    f = scoped.form(
        (v.space, u.space),
        lambda v, u: integral(gradient(u, mesh) @ gradient(v, mesh), mesh),
    )
    assert f.arguments == (v, u)
    assert f.free_functions == ()
    assert f.scope is scoped.form(body, (v, u)).scope
    p, q = function(v.space, "p"), function(u.space, "q")
    g = scoped.partial(f, {v: p})
    assert g.arguments == (u,)
    actual = scoped.partial(g, {u: q})
    expected = partial(form(body, (v, u)), {v: p, u: q})
    assert alpha_equivalent(lower(actual), lower(expected))
