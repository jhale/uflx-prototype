# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from typing import Literal, overload

from . import nodes, types


def boolean(value: bool) -> nodes.Boolean:
    """Construct a scalar predicate from a Python bool."""
    return nodes.Boolean(value)


def complex_literal(
    real: nodes.Integer | nodes.Float, imag: nodes.Integer | nodes.Float
) -> nodes.Complex:
    """Preserve the exact literal nodes of a complex scalar."""
    return nodes.Complex(real, imag)


@overload
def num(value: int | float) -> nodes.Integer | nodes.Float: ...


@overload
def num(value: complex) -> nodes.Integer | nodes.Float | nodes.Complex: ...


def num(value: int | float | complex) -> nodes.Integer | nodes.Float | nodes.Complex:
    # A convenience for the interpreter examples; expression factories never convert numbers.
    if isinstance(value, complex):
        return complex_literal(nodes.Float(value.real), nodes.Float(value.imag))

    return nodes.Integer(value) if isinstance(value, int) else nodes.Float(value)


def zero(
    value_shape: tuple[int | nodes.AbstractExtent, ...],
    free_indices: tuple[tuple[nodes.Index, int | nodes.AbstractExtent], ...],
    argument_spaces: tuple[types.Argument[nodes.AbstractSpace], ...],
    scalar_type: Literal["real", "complex"],
) -> nodes.Zero:
    """Construct a zero with explicit value axes, indices, argument spaces and scalar type."""
    return nodes.Zero(value_shape, free_indices, argument_spaces, scalar_type)
