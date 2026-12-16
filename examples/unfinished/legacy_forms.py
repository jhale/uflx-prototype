# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

"""Build a native UFLx integral and infer its legacy argument slots."""

import basix

from uflx.algorithms import expression_operands, occurs_in_values
from uflx.arithmetic import num
from uflx.calculus import integral
from uflx.forms import form, function
from uflx.geometry import euclidean_space
from uflx.nodes import Function
from uflx_basix.cells import create_topology
from uflx_basix.spaces import function_space, tensor_product


def TestFunction(space):
    return function(space, ("legacy_argument", 0))


def TrialFunction(space):
    return function(space, ("legacy_argument", 1))


class CellMeasure:
    def __init__(self, domain=None):
        self.domain = domain

    def __call__(self, domain):
        return CellMeasure(domain)

    def __rmul__(self, expr):
        if isinstance(expr, (int, float)):
            expr = num(expr)
        domain = expr.domain if self.domain is None else self.domain
        if domain is None:
            raise ValueError("dx needs an explicit domain for a domain-free integrand")
        return integral(expr, domain)


dx = CellMeasure()


def Form(body):
    arguments = {}
    pending = [body]
    seen = set()
    while pending:
        node = pending.pop()
        if node in seen:
            continue
        seen.add(node)
        pending.extend(expression_operands(node))
        if isinstance(node, Function):
            match node.label:
                case ("legacy_argument", slot) if occurs_in_values(node, body):
                    if slot in arguments:
                        raise ValueError(f"multiple arguments in slot {slot}")
                    arguments[slot] = node

    return form(body, tuple(arguments[slot] for slot in sorted(arguments)))


if __name__ == "__main__":
    triangle = basix.CellType.triangle
    domain = create_topology(triangle)
    element = basix.create_element(basix.ElementFamily.P, triangle, 1)
    V = function_space(domain, element)
    W = tensor_product(V, euclidean_space((2,)))
    u = TrialFunction(W)
    v = TestFunction(V)
    f = function(V, "f")

    assert Form(f * u[0] * v * dx) == form(integral(f * u[0] * v, domain), (v, u))
    assert Form(f * v * dx) == form(integral(f * v, domain), (v,))
    assert 1 * dx(domain) == integral(num(1), domain)
