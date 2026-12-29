# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Prepare Basix tabulations for use as constants or inputs to JAX kernels."""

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
    if basix is None:
        return ()

    # Bindings here use whole-cell points. Product evaluation slices the
    # coordinates itself before tabulating each reference factor.
    return discover_table_requests(expression, include_product_factors=False)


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
        tables[request] = element.tabulate(request.order, np.asarray(points, dtype=element.dtype))

    return tables


def quadrature_tables(point_source, cell, bindings, npoints, *, point_index=None):
    """Move the point axis to the front for vmap over this integral's samples."""
    tables = {}
    for key, values in bindings.items():
        if isinstance(key, BasisTable) and key.point_source == point_source:
            element = key.element
            dim = cell.dimension
            shape = (comb(dim + key.order, key.order), npoints, element.dim, element.value_size)
            array = jnp.asarray(values)

            if array.shape != shape or not jnp.issubdtype(array.dtype, jnp.floating):
                raise ValueError(
                    f"expected a floating Basix table with shape {shape}, got {array.shape}"
                )

            tables[key._element_data] = (
                jnp.swapaxes(array, 0, 1) if point_index is None else array[:, point_index]
            )

    return tables
