# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT


from uflx._src.passes.contracts import in_core_normal_form
from uflx._src.passes.pullbacks import pull_backs_expanded
from uflx.arithmetic import add, conjugate, multiply, num
from uflx.calculus import coordinate, directional_derivative, gradient, integral, reference_integral
from uflx.forms import apply, operator, variable
from uflx.geometry import pull_back
from uflx.passes import expand_pull_backs
from uflx.spaces import dual_space

from ..uflx.library import runtime_array
from ..uflx.spaces import space
from .integrals import DIAGONAL, D, K, u
from .meshes import restrictions

V = space("V", None)
v, w = variable("v", V), variable("w", V)
l = variable("l", dual_space(V))
cells = D[0]


def test_pullback_checks_distinguish_side_reads_from_cell_expansions():
    ((parent, inclusion, _),) = restrictions(D, DIAGONAL, "+")
    restricted = pull_back(pull_back(u, parent), inclusion)

    for expr in (restricted, pull_back(u, cells)):
        assert pull_backs_expanded(expr) and in_core_normal_form(expr)
        assert expand_pull_backs(expr) is expr

    for expr in (
        pull_back(coordinate(K), inclusion),
        pull_back(coordinate(D.target), cells),
        pull_back(pull_back(num(3), parent), inclusion),
        pull_back(pull_back(coordinate(D.target), parent), inclusion),
    ):
        assert not pull_backs_expanded(expr)
        assert not in_core_normal_form(expr)
        assert pull_backs_expanded(expand_pull_backs(expr))


def test_the_core_normal_form_allows_the_classes_of_its_table():
    for e in (
        num(1),
        coordinate(K),
        gradient(u, D.target),
        gradient(gradient(u, D.target), D.target),
        integral(num(1), K),
        pull_back(u, cells),
        operator(multiply(v, w), v),
        apply(l, conjugate(w)),
        reference_integral(u, D),
        add(num(1), reference_integral(u, D)),
        runtime_array("q", (2,)),
    ):
        assert in_core_normal_form(e), e


def test_the_core_normal_form_rejects_what_its_table_leaves_out():
    for e in (
        gradient(coordinate(K), K),
        gradient(multiply(u, u), D.target),
        pull_back(multiply(u, u), cells),
        # A cell of the dimension of the domain of the gradient, so the pass rewrites it.
        pull_back(gradient(u, D.target), cells),
        directional_derivative(multiply(v, v), v, w, at=v),
        operator(directional_derivative(multiply(v, v), v, w, at=v), w),
        apply(operator(multiply(v, w), v), w),
    ):
        assert not in_core_normal_form(e), e
