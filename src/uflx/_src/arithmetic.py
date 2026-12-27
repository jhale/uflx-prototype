# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from collections.abc import Callable, Iterable
from functools import reduce

from . import nodes
from .indices import derived_indices
from .literals import num


def add(first: nodes.AbstractExpression, second: nodes.AbstractExpression) -> nodes.Sum:
    return nodes.Sum(first, second)


def multiply(first: nodes.AbstractExpression, second: nodes.AbstractExpression) -> nodes.Product:
    return nodes.Product(first, second)


def divide(
    numerator: nodes.AbstractExpression, denominator: nodes.AbstractExpression
) -> nodes.Division:
    return nodes.Division(numerator, denominator)


def negate(operand: nodes.AbstractExpression) -> nodes.Product:
    return multiply(num(-1), operand)


def subtract(first: nodes.AbstractExpression, second: nodes.AbstractExpression) -> nodes.Sum:
    return add(first, negate(second))


def power(base: nodes.AbstractExpression, exponent: nodes.AbstractExpression) -> nodes.Power:
    return nodes.Power(base, exponent)


def absolute(operand: nodes.AbstractExpression) -> nodes.Absolute:
    return nodes.Absolute(operand)


def conjugate(operand: nodes.AbstractExpression) -> nodes.Conjugate:
    return nodes.Conjugate(operand)


def _entrywise(
    name: str,
    op: Callable[[nodes.AbstractExpression], nodes.AbstractExpression],
    f: nodes.AbstractExpression,
) -> nodes.AbstractExpression:
    from .tensors import component_tensor, indexed

    if f.value_shape == ():
        return op(f)

    k = derived_indices(name, (f,), len(f.value_shape))
    return component_tensor(op(indexed(f, *k)), *k)


def real_part(operand: nodes.AbstractExpression) -> nodes.AbstractExpression:
    return _entrywise("uflx.real_part", nodes.RealPart, operand)


def imaginary_part(operand: nodes.AbstractExpression) -> nodes.AbstractExpression:
    return _entrywise("uflx.imaginary_part", nodes.ImaginaryPart, operand)


def square_root(operand: nodes.AbstractExpression) -> nodes.SquareRoot:
    return nodes.SquareRoot(operand)


def logarithm(operand: nodes.AbstractExpression) -> nodes.Logarithm:
    return nodes.Logarithm(operand)


def total(es: Iterable[nodes.AbstractExpression]) -> nodes.AbstractExpression:
    return reduce(add, es)


def less_than(first: nodes.AbstractExpression, second: nodes.AbstractExpression) -> nodes.LessThan:
    return nodes.LessThan(first, second)


def conditional(
    predicate: nodes.AbstractExpression,
    true_value: nodes.AbstractExpression,
    false_value: nodes.AbstractExpression,
) -> nodes.Conditional:
    return nodes.Conditional(predicate, true_value, false_value)
