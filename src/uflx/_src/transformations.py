# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from typing import Literal, TypeGuard

from . import nodes, types
from .nodes import protocols


def transformation_law(
    variances: tuple[Literal["covariant", "contravariant"], ...], weight: int
) -> types.TransformationLaw:
    """Give the variance of each trailing tensor axis and the density weight."""
    if not isinstance(variances, tuple):
        raise TypeError("expected a tuple of variances")

    if any(v not in ("covariant", "contravariant") for v in variances):
        raise ValueError("unknown variance")

    if type(weight) is not int:
        raise TypeError("weight must be an integer")

    return variances, weight


composition = transformation_law((), 0)
covariant_piola = transformation_law(("covariant",), 0)
contravariant_piola = transformation_law(("contravariant",), 1)


def dual_law(law: types.TransformationLaw) -> types.TransformationLaw:
    """Reverse each variance and negate the density weight."""
    variances, weight = law
    return transformation_law(
        tuple("contravariant" if v == "covariant" else "covariant" for v in variances),
        -weight,
    )


def reference_value(
    expression: nodes.AbstractExpression, space: protocols.MappedFunctionSpace
) -> nodes.PullBack:
    """Read a physical field in the reference representation of a mapped space."""
    if not isinstance(space, nodes.AbstractSpace) or not isinstance(space.domain, nodes.DomainMap):
        raise TypeError("expected a mapped function space")

    if expression.value_shape != space.value_shape:
        raise ValueError("physical value shape differs from the mapped space")

    return nodes.PullBack(expression, space.domain, space.law, False)


def push_forward(
    expression: nodes.AbstractExpression,
    chart: nodes.DomainMap,
    law: types.TransformationLaw,
) -> nodes.PullBack:
    """Transport a reference field to the physical chart using the supplied law."""
    if not isinstance(expression, nodes.AbstractExpression):
        raise TypeError("push_forward requires an expression")

    return nodes.PullBack(expression, chart, law, True)


def is_physical_cell(m: nodes.DomainMap | nodes.Inclusion) -> TypeGuard[nodes.Inclusion]:
    """Whether a map selects a cell of a physical chart."""
    return isinstance(m, nodes.Inclusion) and isinstance(m.target, nodes.DomainMap)


def coefficient_space(read: nodes.AbstractExpression) -> protocols.MappedFunctionSpace | None:
    """A matching pullback reads a mapped function's stored coefficients."""
    match read:
        case nodes.PullBack(
            nodes.Function(mapped_space=space), nodes.DomainMap(is_chart=True) as chart, law, False
        ):
            if space is None or space.domain != chart or space.law != law:
                return None

            return space
        case _:
            return None
