# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Coefficient axes and component numbering shared by reference and point evaluation."""

from math import prod

import numpy as np

from uflx.nodes import ConjugateSpace, EuclideanSpace, SymmetricSpace, TensorProductSpace


def factor_leaves(space):
    if isinstance(space, ConjugateSpace):
        yield from factor_leaves(space.space)
    elif isinstance(space, TensorProductSpace):
        for factor in space.factors:
            yield from factor_leaves(factor)
    else:
        yield space


def coefficient_shape(factors, reference_space):
    """One local DOF axis per leaf, or None when a factor has no known basis."""
    sizes = []
    for factor in factors:
        if isinstance(factor, EuclideanSpace | SymmetricSpace):
            sizes.append(factor.dimension)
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


def component_indices(shape, symmetric):
    """Packed coefficient position of each entry in a fixed-shape value."""
    if symmetric:
        row, col = np.indices(shape)
        i, j = np.maximum(row, col), np.minimum(row, col)
        return i * (i + 1) // 2 + j
    return np.arange(prod(shape)).reshape(shape)
