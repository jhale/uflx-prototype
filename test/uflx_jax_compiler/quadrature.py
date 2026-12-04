# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Numerically integrate test graphs with a caller-selected polynomial degree."""

import basix

from uflx.algorithms import bottom_up, expression_operands, memoized, substitute_values
from uflx.geometry import pull_back
from uflx.nodes import AbstractExpression, CellMap, Function, Integral, PullBack
from uflx.passes import lower
from uflx_basix.cells import BasixCell
from uflx_jax_compiler.interpreter import trace


def lower_with_bindings(expression, bindings):
    """Expose the symbolic chart and field fixtures before compiling their derivatives."""
    expression = lower(
        substitute_values(
            expression,
            {
                key: value
                for key, value in bindings.items()
                if isinstance(value, AbstractExpression)
            },
        )
    )

    def select_cell(node):
        if isinstance(node, PullBack) and isinstance(node.map, CellMap):
            field = node.expression
            values = bindings.get(field) if isinstance(field, Function) else None
            if isinstance(values, dict):
                local = values.get(node.map.cell_slot)
                if isinstance(local, AbstractExpression):
                    return (
                        local if local.domain in (None, node.domain) else pull_back(local, node.map)
                    )
        return node

    while True:
        selected = bottom_up(expression, select_cell)
        if selected is expression:
            return expression
        # A selected field may itself use the cell's coordinate chart.
        expression = lower(selected)


def integrate_at(expression, bindings, *arguments, degree):
    """Lower the expression and supply each reference integral with its own rule."""
    expression = lower_with_bindings(expression, bindings)
    inputs = dict(bindings)

    @memoized
    def visit(walk, node):
        if isinstance(node, Integral):
            domain = node.integration_domain
            if isinstance(domain, BasixCell):
                rule = basix.make_quadrature(domain.cell_type, degree)
            else:
                rule = domain.quadrature(degree)
            inputs[node, domain] = rule
        for child in expression_operands(node):
            walk(child)

    visit(expression)
    return trace(expression, *inputs)(*inputs.values(), *arguments)
