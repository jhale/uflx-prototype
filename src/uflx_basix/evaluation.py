# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

"""Evaluation of reference fields with Basix tabulation tables."""

from collections.abc import Sequence
from math import prod

import numpy as np
from numpy.typing import ArrayLike

from uflx import nodes
from uflx._src.extension import (
    derived_indices,
    promote,
)
from uflx.arithmetic import num
from uflx.tensors import component_tensor, index_sum, tensor
from uflx_extensions.literals import as_real_array
from uflx_extensions.quadrature import evaluate_at_points

from ._layout import (
    check_coefficient_shape,
    coefficient_shape,
    component_indices,
    factor_leaves,
    take_entries,
)
from .basis import BasixBasis, derivative_rows
from .spaces import BasixSpace, as_basix_space


def _reference_tensor(
    shape: Sequence[int], entries: tuple[nodes.AbstractExpression, ...]
) -> nodes.AbstractExpression:
    """Pack scalar entries in value-major order with derivative axes last."""
    if len(entries) != prod(shape):
        raise ValueError("Wrong number of reference tensor entries")

    values = iter(entries)

    def pack(axis: int) -> nodes.AbstractExpression:
        if axis == len(shape):
            return next(values)

        return tensor(tuple(pack(axis + 1) for _ in range(shape[axis])))

    return pack(0)


def _native_value(
    operand: nodes.AbstractExpression,
    points: tuple[nodes.Index, ...],
    dof: nodes.Index | int,
    value_shape: Sequence[int],
    dim: int,
    order: int,
) -> nodes.AbstractExpression:
    rows = derivative_rows(dim, order)
    entries = tuple(
        operand[row, *points, dof, component]
        for component in range(prod(value_shape))
        for row in rows
    )

    return _reference_tensor((*value_shape, *((dim,) * order)), entries)


def _cell_factor(space):
    if isinstance(space, nodes.ValueSpace):
        return space

    ref = as_basix_space(space)
    if ref is None:
        raise TypeError("expected a Basix field space or a value space")

    if not isinstance(ref.domain, nodes.AbstractReferenceCell):
        if len(ref.element_data) != 1:
            raise ValueError("select a reference-cell space for each multi-cell factor")

        return ref[0]

    return ref


def evaluate_reference_field(
    space: nodes.AbstractSpace,
    coefficients: nodes.AbstractExpression | ArrayLike,
    points: Sequence[nodes.AbstractExpression | ArrayLike],
) -> nodes.AbstractExpression:
    """Build the sum-factorised reference values on a Cartesian grid of point sets.

    Supply a tuple of point arrays, one per spatial factor in declaration order.
    Each array has shape (number of points, reference dimension) and may be a
    literal or symbolic input. The result has one axis per point set followed
    by the reference value axes. Mapped spaces supply their reference basis.
    Select a cell explicitly for a topology with multiple cell slots.

    Coefficients have one axis per leaf factor, with the last factor varying
    fastest. For scalar interval spaces U = P2, V = P3 and E = value_space((2,)),
    both tensor_product(U, V, E) and tensor_product(U, tensor_product(V, E))
    accept coefficients shaped (3, 4, 2) or a flat array of length 24,
    with entry ``(i * 4 + j) * 2 + k`` giving component ``k`` for DOFs ``i, j``.

    Each spatial factor contributes a separate sum. Value factors select components.
    basis_table_requests(result) identifies the per-factor native tabulations.
    """
    factors = tuple(map(_cell_factor, factor_leaves(space)))
    grids = tuple(as_real_array(grid) for grid in points)
    spatial = sum(isinstance(factor, BasixSpace) for factor in factors)

    if len(grids) != spatial:
        raise ValueError(f"expected {spatial} factor point sets, got {len(grids)}")

    shape = coefficient_shape(factors, as_basix_space)

    if not isinstance(coefficients, nodes.AbstractExpression):
        data = np.asarray(coefficients)
        check_coefficient_shape(data.shape, shape)
        data = data.reshape(shape)
        coefficients = as_real_array(data.real)

        if np.iscomplexobj(data):
            coefficients = coefficients + num(1j) * as_real_array(data.imag)

    if coefficients.domain is not None or coefficients.free_indices or coefficients.argument_spaces:
        raise ValueError("expected a domain-independent array of local coefficients")

    if coefficients.scalar_type not in ("real", space.scalar_type):
        raise ValueError("coefficient scalar type is incompatible with the space")

    if coefficients.value_shape != shape:
        check_coefficient_shape(coefficients.value_shape, shape)
        coefficients = take_entries(coefficients, np.arange(prod(shape)).reshape(shape))

    coefficients = promote(space, coefficients)
    operands = (space, coefficients, grids)
    dofs = derived_indices("uflx_basix.field_dof", operands, len(factors))
    qs = derived_indices("uflx_basix.field_point", operands, spatial)
    samples = iter(zip(grids, qs, strict=True))
    components = []
    terms = []
    value = coefficients[dofs]

    for pos, (factor, dof) in enumerate(zip(factors, dofs, strict=True)):
        axes = derived_indices(
            "uflx_basix.field_component", (*operands, pos), len(factor.value_shape)
        )

        if isinstance(factor, BasixSpace):
            grid, q = next(samples)
            basis = evaluate_at_points(BasixBasis(factor, 0), grid, q)
            terms.append((basis[dof, *axes], dof))
        elif len(axes) == 1:
            axes = (dof,)
        else:
            positions = component_indices(factor)
            packed = component_tensor(value, dof)
            value = take_entries(packed, positions)[axes]

        components.extend(axes)

    for entry, dof in reversed(terms):
        value = index_sum(entry * value, dof)

    return component_tensor(value, *qs, *components)
