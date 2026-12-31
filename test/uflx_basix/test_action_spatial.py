# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Spatial operators transform a form's output without transforming its arguments."""

from __future__ import annotations

from uflx._src.nodes import Application
from uflx._src.passes.contracts import core_normal_form
from uflx._src.passes.pullbacks import pull_backs_expanded
from uflx.arithmetic import num
from uflx.calculus import coordinate
from uflx.forms import apply, operator, value_space, variable
from uflx.geometry import domain_map, pull_back
from uflx.passes import expand_applications, expand_pull_backs
from uflx.tensors import index, tensor

from ..uflx.spaces import space
from ..uflx.test_action_spatial import OperatorSpace
from .cells import reference_simplex


def setup():
    P, K = value_space((1,)), reference_simplex(1)
    x, t = coordinate(P)[0], coordinate(K)[0]
    v = variable(space("spatial-argument", P, scalar_type="real"), "v")
    A = operator(x * v, v)
    psi = domain_map(K, tensor((num(1) + num(2) * t,)), P)
    return P, K, x, v, A, psi


def test_side_pullback_transforms_output_before_deferral_and_keeps_tuple_family():
    import basix

    from uflx_basix.cells import cell

    from .meshes import restrictions, square

    D, E, _, _ = square(cell(basix.CellType.triangle))
    ((parent, inclusion, _),) = restrictions(D, E, "+")
    V = space("tuple-input", D, scalar_type="real")
    A = variable(OperatorSpace(D, ((V, V),)), "tuple-operator")
    u, v = variable(V, "u"), variable(V, "v")
    k = index("argument-family")
    g = (tensor((u, v))[k], v)
    original = pull_back(pull_back(apply(A, g), parent), inclusion)
    assert not pull_backs_expanded(original)
    out = expand_pull_backs(original)
    assert isinstance(out, Application)
    assert out.arguments[0] == g
    assert out.operator is pull_back(pull_back(A, parent), inclusion)
    assert out.free_indices == original.free_indices
    assert pull_backs_expanded(out) and not core_normal_form(out)
    assert expand_applications(out) is out


def test_pullback_of_bound_form_keeps_binding_entries_in_the_original_space():
    _, _, _, v, A, psi = setup()
    out = expand_pull_backs(pull_back(A, psi))
    assert out.opened.arguments[0].space is v.space
    assert out.argument_spaces == A.argument_spaces
