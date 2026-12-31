# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from typing import Literal, TypeGuard

from . import nodes, types
from .nodes.mapped import transport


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


def reference_value(field: nodes.Variable) -> nodes.ReferenceValue:
    """Read a mapped function's components in its own reference space."""
    if not isinstance(field, nodes.Variable):
        raise TypeError("reference_value requires a mapped function")

    return reference_components(field, field.space)


def reference_components(
    expression: nodes.AbstractExpression, space: nodes.AbstractSpace
) -> nodes.ReferenceValue:
    """Express a physical field in the reference components of a mapped space."""
    data = transport(space)
    if data is None or not isinstance(space.domain, nodes.ParametrisedDomain):
        raise TypeError("expected a mapped function space")

    if expression.value_shape != space.value_shape:
        raise ValueError("physical value shape differs from the mapped space")

    _, law = data
    return nodes.ReferenceValue(expression, space.domain, law)


def push_forward(
    expression: nodes.AbstractExpression,
    domain: nodes.ParametrisedDomain | nodes.Domain | nodes.AbstractReferenceCell,
    law: types.TransformationLaw,
) -> nodes.PushForward:
    """Transport a field with a prescribed law, optionally before choosing coordinates."""
    if not isinstance(expression, nodes.AbstractExpression):
        raise TypeError("push_forward requires an expression")

    return nodes.PushForward(expression, domain, law)


def is_physical_cell(m: nodes.DomainMap | nodes.Inclusion) -> TypeGuard[nodes.Inclusion]:
    """Whether a map selects a cell of a parametrised domain."""
    return isinstance(m, nodes.Inclusion) and isinstance(m.target, nodes.ParametrisedDomain)
