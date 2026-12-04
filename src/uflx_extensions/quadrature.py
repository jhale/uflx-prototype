# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

"""Symbolic sampling and explicit quadrature on reference cells."""

from uflx.algorithms import derived_index, derived_indices
from uflx.geometry import domain_map, euclidean_space, pull_back
from uflx.nodes import AbstractReferenceCell, Index, Integral
from uflx.tensors import component_tensor, index_sum, indexed

from .literals import as_real_array


def _point_map(cell, points, q):
    if not isinstance(cell, AbstractReferenceCell):
        raise ValueError("point evaluation needs a reference cell")
    if not isinstance(q, Index):
        raise TypeError("expected an index for the point rows")
    if len(points.value_shape) != 2 or points.value_shape[1] != cell.dimension:
        raise ValueError("expected reference points of shape (n, tdim)")
    return domain_map(euclidean_space(0), points[q], cell)


def _sample_on_cell(expression, points, q, cell):
    mapping = _point_map(cell, as_real_array(points), q)
    return Integral(pull_back(expression, mapping), mapping.parameter_domain)


def evaluate_at_points(expression, points, q):
    """Evaluate an expression on its reference cell at points[q], leaving q free.

    Points can be a concrete array or a real UFLx operand of shape (n, tdim).
    Free indices and the expression's value shape are preserved.
    """
    return _sample_on_cell(expression, points, q, expression.domain)


def weighted_sum(samples, weights, q):
    """Sum weights[q] times samples over q, preserving all other axes."""
    weights = as_real_array(weights)
    if weights.value_shape != (dict(samples.free_indices).get(q),):
        raise ValueError("expected weights of shape (n,) matching the samples' point index")
    # Keep generated index names stable across the move from uflx_basix.
    axes = derived_indices("uflx_basix.quadrature_component", (samples,), len(samples.value_shape))
    return component_tensor(index_sum(weights[q] * indexed(samples, axes), (q,)), axes)


def apply_quadrature(integral, points, weights):
    """Evaluate one reference-cell integral by sampling its integrand and summing with weights."""
    if not isinstance(integral, Integral):
        raise TypeError("expected a single Integral")
    q = derived_index("uflx_basix.quadrature", integral)
    samples = _sample_on_cell(integral.expression, points, q, integral.integration_domain)
    return weighted_sum(samples, weights, q)
