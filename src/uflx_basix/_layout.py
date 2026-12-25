# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Coefficient axes and component numbering shared by reference and point evaluation."""

from collections.abc import Iterator
from functools import lru_cache
from math import prod

import numpy as np

from uflx import nodes
from uflx.nodes import unconjugated_space
from uflx.tensors import tensor


def factor_leaves(space: nodes.AbstractSpace) -> Iterator[nodes.AbstractSpace]:
    space = unconjugated_space(space)
    if isinstance(space, nodes.MappedSpace):
        space = space.reference_space
    if isinstance(space, nodes.TensorProductSpace):
        for factor in space.factors:
            yield from factor_leaves(factor)
    else:
        yield space


def coefficient_shape(factors, reference_space):
    """One local DOF axis per leaf, or None when a factor has no known basis."""
    sizes = []
    for factor in factors:
        if isinstance(factor, nodes.ValueSpace):
            shape = factor.value_shape
            if any(not isinstance(n, int) for n in shape):
                raise ValueError("finite element coefficients require fixed extents")
            sizes.append(prod(shape))
        else:
            ref = reference_space(factor)
            if ref is None:
                return None
            sizes.append(ref.num_dofs)
    return tuple(sizes)


def check_coefficient_shape(actual, shape):
    flat = (prod(shape),)
    if actual not in (shape, flat):
        raise ValueError(f"expected coefficient shape {shape} or {flat}, got {actual}")


@lru_cache
def component_indices(space: nodes.ValueSpace) -> np.ndarray:
    """Coefficient indices arranged in the shape of the value."""
    positions = np.arange(prod(space.value_shape)).reshape(space.value_shape)
    positions.setflags(write=False)
    return positions


def take_entries(vector, positions):
    """Build a shaped view of a symbolic vector using fixed integer selectors."""
    if positions.ndim == 0:
        return vector[int(positions)]
    if not positions.size:
        return nodes.Zero(
            positions.shape, vector.free_indices, vector.argument_spaces, vector.scalar_type
        )
    return tensor(tuple(take_entries(vector, part) for part in positions))
