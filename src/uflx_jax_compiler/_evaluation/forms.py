# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Lexical form slots, supplied fields and simultaneous directional derivatives."""

from dataclasses import replace
from typing import TypeAlias

import jax.numpy as jnp

from uflx.algorithms import promote
from uflx.nodes import AbstractExpression, Conjugate, ReferenceValue, ScalarType
from uflx.typing import Argument, MappedFunctionSpace

from .._basix import basix_space
from .context import (
    BoundExpression,
    Evaluation,
    OperandRead,
    OperandSignature,
    RequestValue,
    Sample,
    as_argument,
)
from .finite_elements import fields

_Supplied: TypeAlias = BoundExpression | tuple["_Supplied", ...]


def conjugated(value):
    if isinstance(value, tuple):
        return tuple(conjugated(v) for v in value)
    if isinstance(value, AbstractExpression):
        return Conjugate(value)
    if isinstance(value, BoundExpression):

        def request(site, slots, reference_space=None):
            result = yield value.request(
                site, tuple(conjugated(arg) for arg in slots), reference_space
            )
            return conjugated(result)

        return replace(value, request=request)
    if callable(value):
        return lambda *args: conjugated(value(*(conjugated(arg) for arg in args)))
    return jnp.conj(value)


def function_value(node, bindings, site, arguments, read):
    space = node.space
    domain = space.domain
    element_space = basix_space(space)
    if element_space is not None:
        return fields.field_value(node, element_space, bindings, site, read)
    value = bindings[node]
    if isinstance(value, dict):
        value = value[site.slot(domain)]
    if isinstance(value, AbstractExpression):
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
    operand: Argument[AbstractExpression],
    signature: Argument[OperandSignature],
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
        at: Sample, slots: tuple[object, ...], reference_space: MappedFunctionSpace | None = None
    ) -> Evaluation:
        field = operand if reference_space is None else ReferenceValue(operand, reference_space)
        result = yield OperandRead(request, field, at, slots)
        if signature.scalar_type == ScalarType.complex:
            return jnp.asarray(result, dtype=None if jnp.iscomplexobj(result) else complex)
        return result

    return BoundExpression(signature, read)


def form_bindings(declarations, arguments):
    bindings = {}

    def bind(entry, value):
        if isinstance(entry, tuple):
            for member, item in zip(entry, value, strict=True):
                bind(member, item)
        elif isinstance(entry, Conjugate):
            bindings[entry.operand] = conjugated(value)
        else:
            bindings[entry] = value

    for entry, value in zip(declarations, arguments, strict=True):
        bind(entry, value)
    return bindings
