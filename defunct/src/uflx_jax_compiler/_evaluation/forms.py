# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Lexical form slots, supplied fields and simultaneous directional derivatives."""

from collections.abc import Callable
from dataclasses import replace
from typing import TypeAlias

import jax.numpy as jnp

from uflx import nodes, types
from uflx._src.extension import promote
from uflx.arithmetic import conjugate
from uflx.extension import unconjugated_space

from .context import (
    BoundExpression,
    Evaluation,
    OperandRead,
    RequestValue,
    Sample,
    as_argument,
    lookup,
    operand_value,
)
from .finite_elements import as_basix_space, fields, products

_Supplied: TypeAlias = BoundExpression | tuple["_Supplied", ...]


def conjugated(value):
    if isinstance(value, tuple):
        return tuple(conjugated(v) for v in value)

    if isinstance(value, nodes.AbstractExpression):
        return conjugate(value)

    if isinstance(value, BoundExpression):

        def request(site, slots, transform=None):
            result = yield value.request(site, tuple(conjugated(arg) for arg in slots), transform)
            return conjugated(result)

        return replace(value, request=request)

    if callable(value):
        return lambda *args: conjugated(value(*(conjugated(arg) for arg in args)))

    return jnp.conj(value)


def function_value(node, bindings, site, arguments, read):
    space = node.space
    domain = space.domain
    product = unconjugated_space(space)

    if isinstance(product, nodes.TensorProductSpace) and products.basis_size(product) is not None:
        value = lookup(bindings, node, f"coefficients:{node.label}")
        if isinstance(value, nodes.AbstractExpression):
            return read(value, arguments)

        if callable(value):
            return value(site.points[domain]) if domain is not None else value()

        return products.coefficient_value(product, value, site, bindings)

    element_space = as_basix_space(space)
    if element_space is not None:
        coefficients = lookup(bindings, node, f"coefficients:{node.label}")
        return fields.field_value(element_space, coefficients, site, read)

    value = bindings[node]
    if isinstance(value, dict):
        value = value[site.slot(domain)]

    if isinstance(value, nodes.AbstractExpression):
        return read(value, arguments)

    if space.argument_spaces:
        value = value(*(as_argument(arg, site) for arg in arguments))
        if isinstance(value, dict):
            value = value[site.slot(domain)]

    if callable(value) and domain is not None:
        value = value(site.points[domain])
    elif callable(value) and not space.argument_spaces:
        value = value()

    return jnp.asarray(value) if isinstance(value, (tuple, list)) else value


def supplied(
    operand: types.Argument[nodes.AbstractExpression],
    signature: types.Argument[nodes.AbstractExpression | nodes.AbstractSpace],
    request: RequestValue,
) -> _Supplied:
    """Defer each slot member so a conditional reads it inside the selected branch."""
    if isinstance(operand, tuple) and isinstance(signature, tuple):
        return tuple(supplied(m, s, request) for m, s in zip(operand, signature, strict=True))

    if isinstance(operand, tuple) or isinstance(signature, tuple):
        raise TypeError("operand and signature must have matching tuple structures")

    # Share the signed-zero convention of symbolic slot substitution.
    operand = promote(signature, operand)

    def read(
        at: Sample,
        slots: tuple[object, ...],
        transform: Callable[[nodes.AbstractExpression], nodes.AbstractExpression] | None = None,
    ) -> Evaluation:
        field = operand if transform is None else transform(operand)
        result = yield OperandRead(request, field, at, slots)
        return operand_value(signature, result)

    return BoundExpression(signature, read)


def form_bindings(declarations, arguments):
    bindings = {}

    def bind(entry, value):
        if isinstance(entry, tuple):
            for member, item in zip(entry, value, strict=True):
                bind(member, item)
        elif isinstance(entry, nodes.Conjugate):
            bindings[entry.operand] = conjugated(value)
        else:
            bindings[entry] = value

    for entry, value in zip(declarations, arguments, strict=True):
        bind(entry, value)

    return bindings
