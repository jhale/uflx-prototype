# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import basix

from uflx import spaces
from uflx.calculus import gradient, reference_integral
from uflx.forms import operator, variable
from uflx.geometry import composition, inverse, parametrisation, pull_back
from uflx.passes import lower
from uflx.spaces import euclidean_space, tensor_product_space
from uflx_basix.cells import cell
from uflx_basix.spaces import function_space
from uflx_extensions.quadrature import apply_quadrature, discrete_integral


def test_pickled_poisson_form_in_spawned_process():
    triangle = basix.CellType.triangle
    T = cell(triangle)
    p1 = basix.create_element(basix.ElementFamily.P, triangle, 1)
    V = function_space(T, p1)
    x = variable("x", tensor_product_space(function_space(T, p1), euclidean_space(T.dimension)))
    mesh = parametrisation(x)

    u, v = variable("u", V), variable("v", V)
    gu, gv = (
        gradient(pull_back(f, inverse(mesh.target), composition), mesh.target) for f in (u, v)
    )
    a_ref = lower(reference_integral(gv @ gu, mesh))
    rule = basix.make_quadrature(triangle, 0)
    W_star = spaces.dual_space(spaces.function_space("W", T, spaces.euclidean_space()))
    a = operator(apply_quadrature(a_ref, discrete_integral(W_star, rule)), v, u)

    with ProcessPoolExecutor(
        max_workers=1, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        assert pool.submit(getattr, a, "digest").result() == a.digest
