# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Prepare Basix tabulations for use as constants or inputs to JAX kernels."""

from dataclasses import dataclass
from math import comb

import jax.numpy as jnp
import numpy as np

from uflx_basix.tabulation import BasisTable
from uflx_basix.tabulation import basis_table_requests as discover_table_requests
from uflx_extensions.literals import literal_values

from . import basix


def basis_table_requests(expression):
    """Return optional basis-table inputs for :func:`uflx_jax_compiler.interpreter.trace`.

    Requests are in traversal order. Each identifies a point source, a native
    Basix element and the highest reference derivative needed there.
    """
    return discover_table_requests(expression) if basix is not None else ()


@dataclass(frozen=True)
class _FixedTable:
    rows: np.ndarray


def native_table(element, order, points):
    """Tabulate native basis rows, using exact barycentric derivatives on a P1 simplex."""
    rows = element.tabulate(order, points)
    if (
        order
        and element.family == basix.ElementFamily.P
        and element.degree == 1
        and point_independent_derivative(element, 1)
        and not element.dof_ordering
        and element.interpolation_is_identity
        and np.array_equal(element.points, basix.geometry(element.cell_type))
    ):
        dim = points.shape[1]
        rows[1 : dim + 1, :, :, 0] = np.column_stack((-np.ones(dim), np.eye(dim)))[:, None, :]
    return rows


def fixed_basis_tables(expression, inputs):
    requests = basis_table_requests(expression)
    declared = {key for key in inputs if isinstance(key, BasisTable)}
    if not declared.issubset(requests):
        raise ValueError("basis table is not requested by this expression")

    tables = {}
    for request in requests:
        if request in inputs or request.point_source in inputs:
            continue

        try:
            points = literal_values(request.point_source)
        except ValueError:
            continue

        element = request.element
        tables[request] = _FixedTable(
            native_table(element, request.order, np.asarray(points, dtype=element.dtype))
        )

    return tables


def point_independent_derivative(element, order):
    """Whether a derivative of this total-degree polynomial is constant."""
    return (
        element.polyset_type == basix.PolysetType.standard
        and element.cell_type
        in (basix.CellType.interval, basix.CellType.triangle, basix.CellType.tetrahedron)
        and 0 <= element.embedded_superdegree <= order
    )


def quadrature_tables(point_source, cell, bindings, npoints, *, point_index=None):
    """Move the point axis to the front for vmap over this integral's samples."""
    tables = {}
    for key, values in bindings.items():
        if isinstance(key, BasisTable) and key.point_source == point_source:
            element = key.element
            dim = cell.dimension
            shape = (comb(dim + key.order, key.order), npoints, element.dim, element.value_size)
            fixed = isinstance(values, _FixedTable)
            array = jnp.asarray(values.rows if fixed else values)
            if array.shape != shape or not jnp.issubdtype(array.dtype, jnp.floating):
                raise ValueError(
                    f"expected a floating Basix table with shape {shape}, got {array.shape}"
                )

            data = key._element_data
            if point_index is None:
                tables[data] = jnp.swapaxes(array, 0, 1)
            else:
                tables[data] = array[:, point_index]
                # Top-degree derivatives of polynomials on a simplex are constants.
                # Preserve that independence when the sample index is vmapped.
                if fixed and npoints:
                    for order in range(1, key.order + 1):
                        if point_independent_derivative(element, order):
                            tables[data, order] = array[:, 0]

    return tables
