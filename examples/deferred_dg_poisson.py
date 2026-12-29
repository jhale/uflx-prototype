# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

"""Delay trace evaluation by binding the linear functionals of each DG side."""

from dataclasses import dataclass

import basix
import numpy as np

from uflx import algorithms, nodes
from uflx.arithmetic import num
from uflx.binding import value_substitution
from uflx.calculus import gradient, integral
from uflx.forms import dual_space, form, function, partial, tensor_product, value_space
from uflx.passes import expand_applications
from uflx.tensors import index
from uflx_basix.cells import cell
from uflx_basix.discretisation import discretise, dofs, tabulate_blocks
from uflx_basix.facets import reference_facet_area_vector, sample_facet
from uflx_basix.spaces import function_space
from uflx_extensions.quadrature import weighted_sum
from uflx_extensions.reference_geometry import conormal_density, grad
from uflx_extensions.runtime_arrays import runtime_array
from uflx_jax_compiler.interpreter import trace


@dataclass(frozen=True, slots=True)
class Side:
    x: nodes.Function
    number: nodes.AbstractExpression
    orientation: nodes.AbstractExpression
    operators: dict[nodes.Form, nodes.Function]


def side(x, V, number, orientation):
    """Declare value, reference gradient and coordinate Jacobian evaluation."""
    w = function(V, "w")
    operators = {}
    # Alpha-equivalent definitions give the same key for the trial and test fields.

    for name, f, argument in (
        ("value", w, w),
        ("gradient", gradient(w), w),
        ("jacobian", gradient(x), x),
    ):
        space = tensor_product(dual_space(argument.space), value_space(f.value_shape))
        operators[form(f, argument)] = function(space, (name, number, orientation))

    return Side(x, number, orientation, operators)


def restrict(f, S):
    """Apply the same linear operator to trial and test functions of the same space."""

    def evaluate(e):
        match e:
            case nodes.Gradient(nodes.Function() as w) | (nodes.Function() as w) if (
                w.domain is not None
            ):
                return partial(S.operators[form(e, w)], w)

        return None

    return algorithms.top_down(f, evaluate)


def geometry(S):
    N = reference_facet_area_vector(S.x.domain, S.number)
    n, ds = conormal_density(S.x, N)
    return restrict(n, S), restrict(ds, S)


def jump(w, F):
    plus, minus = F
    n0, _ = geometry(plus)
    n1, _ = geometry(minus)
    return restrict(w[0], plus) * n0 + restrict(w[1], minus) * n1


def average(fields, F):
    plus, minus = F
    return (restrict(fields[0], plus) + restrict(fields[1], minus)) / num(2)


def integrate(f, F):
    _, ds = geometry(F[0])
    return integral(f * ds, cell(basix.CellType.interval))


def sipg(v, u, F):
    def gradients(w):
        return tuple(grad(wi, S.x) for wi, S in zip(w, F, strict=True))

    jump_u, jump_v = jump(u, F), jump(v, F)
    avg_u = average(gradients(u), F)
    avg_v = average(gradients(v), F)
    penalty = num(10) / integrate(num(1), F)
    integrand = penalty * (jump_u @ jump_v) - avg_u @ jump_v - avg_v @ jump_u

    return form(integrate(integrand, F), v, u)


def discretise_facet(a, F):
    """Change fields and their dual operators to DOF spaces simultaneously."""
    body, (test, trial) = a.opened
    replacements = {w: dofs(w) for w in (*test, *trial)}
    evaluations = {}

    for S in F:
        replacements[S.x] = dofs(S.x)

        for definition, operator in S.operators.items():
            local = discretise(definition)
            (data,) = local.bound()
            space = tensor_product(dual_space(data.space), value_space(operator.value_shape))
            discrete = function(space, operator.label)
            replacements[operator] = discrete
            evaluations[discrete] = S, local

    expr = value_substitution(replacements)(body)
    return form(expr, tuple(map(dofs, test)), tuple(map(dofs, trial))), evaluations


def sample(local, evaluations, rule):
    points, weights = rule

    def evaluation(operator, q):
        S, definition = evaluations[operator]
        body, args = definition.opened
        values = sample_facet(
            body, S.x.domain, points, q, local_facet=S.number, permutation=S.orientation
        )
        return form(values, *args)

    def integrate_at_points(e):
        if not isinstance(e, nodes.Integral):
            return e

        q = index(("quadrature", e))
        used = tuple(op for op in algorithms.walk(e.expression) if op in evaluations)
        integrand = form(e.expression, *used)
        values = partial(integrand, *(evaluation(op, q) for op in used))
        return weighted_sum(expand_applications(values), weights, q)

    # The length integral binds its own point index before the outer integral.
    return algorithms.bottom_up(local, integrate_at_points)


triangle = basix.CellType.triangle
P1 = basix.create_element(basix.ElementFamily.P, triangle, 1)
K = cell(triangle)
V = function_space(K, P1)
X = tensor_product(V, value_space((2,)))
x = (function(X, "x+"), function(X, "x-"))
u = (function(V, "u+"), function(V, "u-"))
v = (function(V, "v+"), function(V, "v-"))

facets = runtime_array("facets", shape=(2,), dtype=np.int32)
orientations = runtime_array("orientations", shape=(2,), dtype=np.uint8)

F = tuple(side(x[i], V, facets[i], orientations[i]) for i in range(2))
a = sipg(v, u, F)
local, evaluations = discretise_facet(a, F)

rule = basix.make_quadrature(basix.CellType.interval, 4)
sampled = sample(local, evaluations, rule)
blocks, tables = tabulate_blocks(sampled)
(vp, vm), (up, um) = sampled.opened.arguments
kernels = {
    key: trace(block, *map(dofs, x), facets, orientations, *tables) for key, block in blocks.items()
}


def matrix(plus, minus, local_facets, permutations):
    values = {
        key: kernel(plus, minus, local_facets, permutations, *tables.values())
        for key, kernel in kernels.items()
    }
    return np.block([[values[vp, up], values[vp, um]], [values[vm, up], values[vm, um]]])


# The shared diagonal runs in opposite directions on the two reference edges.
plus = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
minus = np.array([[1.0, 1.0], [0.0, 1.0], [1.0, 0.0]])
A = matrix(plus, minus, np.array([0, 0], np.int32), np.array([0, 1], np.uint8))
print(A)
