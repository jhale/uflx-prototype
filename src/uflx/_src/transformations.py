# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from typing import Literal

from . import nodes, types
from .nodes.domains import ambient_dimension, intrinsic_dimension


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


def mapped_shape(
    law: types.TransformationLaw,
    shape: tuple[int | nodes.AbstractExtent, ...],
    domain: nodes.Domain | nodes.AbstractReferenceCell,
    *,
    inverse_map: bool = False,
) -> tuple[int | nodes.AbstractExtent, ...]:
    """Change the trailing axis extents between reference and physical coordinates."""
    source, target = intrinsic_dimension(domain), ambient_dimension(domain)
    if inverse_map:
        source, target = target, source

    return component_shape(law, shape, source, target)


def component_shape(
    law: types.TransformationLaw,
    shape: tuple[int | nodes.AbstractExtent, ...],
    source: int | nodes.AbstractExtent,
    target: int | nodes.AbstractExtent,
) -> tuple[int | nodes.AbstractExtent, ...]:
    """Transform the trailing axes using the dimensions of the parametrised domain."""
    variances, _ = transformation_law(*law)
    rank = len(variances)
    if rank > 0 and shape[-rank:] != (source,) * rank:
        raise ValueError("transformed axes have the wrong extent")

    return (*shape[: len(shape) - rank], *(target,) * rank)
