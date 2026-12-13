# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from typing import Literal

from . import nodes, types


def num(value: int | float | complex) -> nodes.Integer | nodes.Float | nodes.Complex:
    # A convenience for the interpreter examples; expression factories never convert numbers.
    if isinstance(value, complex):
        return nodes.Complex(nodes.Float(value.real), nodes.Float(value.imag))
    return nodes.Integer(value) if isinstance(value, int) else nodes.Float(value)


def zero(
    value_shape: tuple[int | nodes.AbstractExtent, ...],
    free_indices: tuple[tuple[nodes.Index, int | nodes.AbstractExtent], ...],
    argument_spaces: tuple[types.Argument[nodes.AbstractFunctionSpace], ...],
    scalar_type: Literal["real", "complex"],
) -> nodes.Zero:
    return nodes.Zero(value_shape, free_indices, argument_spaces, scalar_type)
