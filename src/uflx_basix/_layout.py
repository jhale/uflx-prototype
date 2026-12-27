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

from uflx import nodes, protocols
from uflx.arithmetic import zero
from uflx.extension import unconjugated_space
from uflx.tensors import tensor


def reference_space(space: nodes.AbstractSpace) -> nodes.AbstractSpace:
    """Strip conjugation and physical mapping before inspecting the reference basis."""
    space = unconjugated_space(space)
    if isinstance(space, protocols.MappedFunctionSpace):
        return unconjugated_space(space.reference_space)

    return space


def factor_leaves(space: nodes.AbstractSpace) -> Iterator[nodes.AbstractSpace]:
    space = reference_space(space)
    if isinstance(space, nodes.TensorProductSpace):
        for factor in space.factors:
            yield from factor_leaves(factor)
    else:
        yield space


def split_value(
    space: nodes.AbstractSpace,
) -> tuple[tuple[nodes.AbstractSpace, ...], nodes.ValueSpace | None]:
    """Separate an optional trailing value factor from the spatial factors."""
    factors = tuple(factor_leaves(space))
    if isinstance(factors[-1], nodes.ValueSpace):
        return factors[:-1], factors[-1]

    return factors, None


def coefficient_shape(factors, as_basix_space):
    """One local DOF axis per leaf, or None when a factor has no known basis."""
    sizes = []
    for factor in factors:
        if isinstance(factor, nodes.ValueSpace):
            shape = factor.value_shape
            if any(not isinstance(n, int) for n in shape):
                raise ValueError("finite element coefficients require fixed extents")

            sizes.append(prod(shape))
        else:
            ref = as_basix_space(factor)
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
        return zero(
            positions.shape, vector.free_indices, vector.argument_spaces, vector.scalar_type
        )

    return tensor(tuple(take_entries(vector, part) for part in positions))
