# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from typing import Literal

from . import nodes, types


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


def transport(
    expression: nodes.AbstractExpression,
    domain: nodes.Domain,
    law: types.TransformationLaw,
) -> nodes.PullBack:
    """Define a physical field by its reference components and transformation law.

    Use transform_components with a Jacobian for explicit physical values.
    """
    return nodes.PullBack(expression, domain, law)
