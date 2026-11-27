# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

"""Symbolic quadrature on Basix reference cells."""

from uflx.algorithms import derived_index, derived_indices
from uflx.nodes import Integral, Zero
from uflx.tensors import component_tensor, index_sum, indexed

from .evaluation import _real_array, evaluate_at_points


def weighted_sum(samples, weights, q):
    """Sum weights[q] times samples over q, preserving all other axes."""
    weights = _real_array(weights)
    if weights.value_shape != (dict(samples.free_indices).get(q),):
        raise ValueError("expected weights of shape (n,) matching the samples' point index")
    axes = derived_indices("uflx_basix.quadrature_component", (samples,), len(samples.value_shape))
    total = component_tensor(index_sum(weights[q] * indexed(samples, axes), (q,)), axes)
    if weights.value_shape == (0,):
        # Drop the integrand and any nested quadrature requirements for an empty rule.
        return Zero(total.value_shape, total.free_indices, total.argument_spaces, total.scalar_type)
    return total


def apply_quadrature(integral, points, weights):
    """Evaluate one reference-cell integral by sampling its integrand and summing with weights."""
    if not isinstance(integral, Integral):
        raise TypeError("expected a single Integral")
    q = derived_index("uflx_basix.quadrature", integral)
    samples = evaluate_at_points(integral.expression, points, q, cell=integral.integration_domain)
    return weighted_sum(samples, weights, q)
