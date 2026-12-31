# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT


from uflx._src.passes.contracts import in_core_normal_form
from uflx._src.passes.pullbacks import pull_backs_expanded
from uflx.arithmetic import add, conjugate, multiply, num
from uflx.calculus import coordinate, directional_derivative, gradient
from uflx.forms import dual_space, form, function, partial
from uflx.geometry import pull_back
from uflx.passes import expand_pull_backs

from ..testutil import integrate
from ..uflx.library import runtime_array
from ..uflx.spaces import space
from .integrals import DIAGONAL, D, K, u
from .meshes import restrictions

V = space("V", None)
v, w = function(V, "v"), function(V, "w")
l = function(dual_space(V), "l")
cells = D[0]


def test_pullback_checks_distinguish_side_reads_from_cell_expansions():
    ((parent, inclusion, _),) = restrictions(D, DIAGONAL, "+")
    restricted = pull_back(pull_back(u, parent), inclusion)

    for expr in (restricted, pull_back(u, cells)):
        assert pull_backs_expanded(expr) and in_core_normal_form(expr)
        assert expand_pull_backs(expr) is expr

    for expr in (
        pull_back(coordinate(K), inclusion),
        pull_back(coordinate(D), cells),
        pull_back(pull_back(num(3), parent), inclusion),
        pull_back(pull_back(coordinate(D), parent), inclusion),
    ):
        assert not pull_backs_expanded(expr)
        assert not in_core_normal_form(expr)
        assert pull_backs_expanded(expand_pull_backs(expr))


def test_the_core_normal_form_allows_the_classes_of_its_table():
    for e in (
        num(1),
        coordinate(K),
        gradient(u, D),
        gradient(gradient(u, D), D),
        integrate(num(1), K),
        pull_back(u, cells),
        form(multiply(v, w), v),
        partial(l, conjugate(w)),
        runtime_array("q", (2,)),
    ):
        assert in_core_normal_form(e), e


def test_the_core_normal_form_rejects_what_its_table_leaves_out():
    for e in (
        gradient(coordinate(K), K),
        gradient(multiply(u, u), D),
        integrate(u, D),
        pull_back(multiply(u, u), cells),
        # A cell of the dimension of the domain of the gradient, so the pass rewrites it.
        pull_back(gradient(u, D), cells),
        directional_derivative(multiply(v, v), v, w, at=v),
        form(directional_derivative(multiply(v, v), v, w, at=v), w),
        partial(form(multiply(v, w), v), w),
        add(num(1), integrate(u, D)),
    ):
        assert not in_core_normal_form(e), e
