# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Interpolate Basix shape functions at JAX reference coordinates."""

from functools import lru_cache
from itertools import combinations, product

import basix
import jax
import jax.numpy as jnp
import numpy as np
from basix import CellType


def _simplex_rule(degree, dim):
    """Equispaced simplex nodes and their weights in barycentric coordinates."""
    indices = np.array([k for k in product(range(degree + 1), repeat=dim) if sum(k) <= degree])
    alpha = np.column_stack((degree - indices.sum(axis=1), indices))

    # For node alpha, the Lagrange polynomial is the product of binomials
    # binom(degree * bary[i], alpha[i]) over the barycentric coordinates.
    # Multiply exactly degree affine factors per node. AD then exposes the
    # constant top derivative to vmap, including the gradient of any P1 field.
    factors = [[(j, k) for j, a in enumerate(row) for k in range(a)] for row in alpha]
    columns = tuple(np.asarray(column).T for column in zip(*factors, strict=True))

    def weights(point):
        bary = jnp.concatenate((jnp.array([1 - point.sum()]), point))
        values = jnp.ones(len(indices), dtype=point.dtype)

        for axes, k in columns:
            values = values * ((degree * bary[axes] - k) / (k + 1))

        return values

    return indices / max(degree, 1), weights


def _line_rule(degree):
    # Chebyshev nodes stay inside the interval, including on a collapsed pyramid.
    n = degree + 1
    nodes = (1 - np.cos(np.pi * (np.arange(n) + 0.5) / n)) / 2
    others = np.array([np.delete(nodes, i) for i in range(n)])
    denominators = nodes[:, None] - others

    def weights(t):
        values = jnp.ones(n, dtype=t.dtype)
        for other, denominator in zip(others.T, denominators.T, strict=True):
            values = values * ((t - other) / denominator)

        return values

    return nodes[:, None], weights


def _macro_simplex_charts(cell):
    verts = basix.geometry(cell)
    pieces = [(verts + v) / 2 for v in verts]
    midpoints = [(a + b) / 2 for a, b in combinations(verts, 2)]

    if cell == CellType.triangle:
        pieces.append(midpoints)
    else:
        ab, ac, ad, bc, bd, cd = midpoints
        # The four tetrahedra in the central octahedron share the ac--bd diagonal.
        pieces.extend([[ac, bd, a, b] for a, b in ((ab, ad), (ab, bc), (bc, cd), (cd, ad))])

    pieces = np.asarray(pieces)
    return pieces[:, 0], pieces[:, 1:] - pieces[:, :1]


def _macro_simplex_slot(cell, point):
    """Select a midpoint-refinement chart with Basix's facet tie-breaking."""
    corners = [point.sum() < 0.5, *(point > 0.5)]
    if cell == CellType.tetrahedron:
        x, y, z = point
        corners.extend([((y + z) < 0.5) & ((x + y) < 0.5), (y + z) < 0.5, (x + y) > 0.5])

    return jnp.select(corners, tuple(range(len(corners))), default=len(corners))


@lru_cache(maxsize=32)
def _interpolation_data(element_data, dim, order):
    """Cache host tabulation and interpolation data shared by fields and JAX traces."""
    element = element_data.native
    cell, degree = element.cell_type, element.embedded_superdegree
    if not dim:
        vertices = basix.geometry(cell).astype(element.dtype, copy=False)
        return element.tabulate(order, vertices)[:, 0], (), None

    simplex = cell in (CellType.triangle, CellType.tetrahedron)
    if simplex:
        axes, rules = (slice(None),), (_simplex_rule(degree, dim),)
    elif cell == CellType.prism:
        axes, rules = (slice(2), 2), (_simplex_rule(degree, 2), _line_rule(degree))
    else:
        axes, rules = range(dim), (_line_rule(degree),) * dim

    nodes = np.array([np.concatenate(parts) for parts in product(*(x for x, _ in rules))])

    macro = element.polyset_type == basix.PolysetType.macroedge
    if macro and simplex:
        origins, charts = _macro_simplex_charts(cell)
        inverses = np.linalg.inv(charts)
        nodes = nodes @ charts + origins[:, None, :]

        def locate(point):
            slot = _macro_simplex_slot(cell, point)
            return (point - jnp.asarray(origins)[slot]) @ jnp.asarray(inverses)[slot], slot

    elif macro:
        halves = np.array(list(product((0, 1), repeat=dim)))
        strides = 2 ** np.arange(dim - 1, -1, -1)
        nodes = (nodes + halves[:, None, :]) / 2

        def locate(point):
            half = (point > 0.5).astype(int)
            return 2 * point - half, half @ strides

    elif cell == CellType.pyramid:
        nodes[:, :2] *= 1 - nodes[:, 2:]

        def locate(point):
            x, y, z = point

            # Basix defines the reciprocal height as one at the apex.
            height = 1 - z + jax.lax.stop_gradient(jnp.where(z == 1, 1, 0))
            return (x / height, y / height, z), 0

    else:
        locate = None

    grid = nodes.reshape(-1, dim).astype(element.dtype)
    rows = np.moveaxis(element.tabulate(order, grid), 0, 1)
    shape = (-1, *(len(x) for x, _ in rules), *rows.shape[1:])
    weights = tuple((axis, rule) for axis, (_, rule) in zip(axes, rules, strict=True))

    return rows.reshape(shape), weights, locate


def tabulate_rows(element_data, point, order):
    """Evaluate native Basix rows at a runtime reference point."""
    if order:
        element = element_data.native
        if (
            element.polyset_type != basix.PolysetType.standard
            or element.cell_type == CellType.pyramid
        ):
            raise ValueError(
                "Expected a Basix derivative table. Use fixed reference points or "
                "basis_table_requests()"
            )

        # Top-order simplex derivatives are constant, even at a dynamic point.
        if (
            element.cell_type in (CellType.interval, CellType.triangle, CellType.tetrahedron)
            and 0 <= element.embedded_superdegree <= order
        ):
            origin = np.zeros((1, len(point)), dtype=element.dtype)
            return jnp.asarray(element.tabulate(order, origin)[:, 0], dtype=point.dtype)

    point = jnp.asarray(point, dtype=float)
    dim = len(point)
    rows, weights, locate = _interpolation_data(element_data, dim, order)

    if not dim:
        return jnp.asarray(rows)

    coordinates, slot = (point, 0) if locate is None else locate(point)
    table = jnp.asarray(rows, dtype=point.dtype)[slot]

    for axis, rule in weights:
        table = jnp.tensordot(rule(coordinates[axis]), table, axes=1)

    return table
