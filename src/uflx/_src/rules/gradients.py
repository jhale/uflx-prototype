# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Construction and retention of spatial gradients."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from ..algorithms.names import derived_index, derived_indices
from ..nodes import ComponentTensor, Coordinate, Gradient, Indexed, PullBack, PushForward
from ..nodes.domains import SpatialDomain, coordinate_dimension, dimension
from ..nodes.static import field_terminal
from .coordinates import chained, piola_law

if TYPE_CHECKING:
    from ..nodes.expressions import AbstractExpression
    from ..nodes.indices import Index


def gradient_from_partials(
    f: AbstractExpression,
    P: SpatialDomain,
    partial: Callable[[AbstractExpression, SpatialDomain, Index], AbstractExpression],
) -> ComponentTensor:
    """ST08. Reconstruct the gradient from component derivatives."""
    j = derived_index("uflx.apply_gradients", f, P, "j")
    axes = derived_indices("uflx.apply_gradients", (f, P), len(f.value_shape))
    df = partial(f, P, j)
    return ComponentTensor(Indexed(df, axes) if axes != () else df, (*axes, j))


def gradient_remains(f: AbstractExpression, P: SpatialDomain) -> bool:
    """ST12. Retain whole gradients of fields and mapped values."""
    identity = isinstance(f, Coordinate) and dimension(P) == coordinate_dimension(P)
    leaf = field_terminal(f) or isinstance(f, PullBack | Gradient | PushForward)
    return (
        f.domain is not None
        and (leaf or piola_law(f) is not None)
        and not identity
        and not chained(f)
    )


def gradient_component(f: AbstractExpression, P: SpatialDomain, j: Index) -> AbstractExpression:
    """ST09. Select a component of a retained gradient; also its partial type."""
    from ..tensors import component_tensor, indexed

    axes = derived_indices("uflx.apply_gradients", (f, P), len(f.value_shape))
    return component_tensor(indexed(Gradient(f, P), (*axes, j)), axes)
