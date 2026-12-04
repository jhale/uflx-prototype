# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Numerical evaluation of field pull-backs."""

import jax.numpy as jnp

from uflx.nodes import AbstractTopology, CellMap, Mesh, SideMap
from uflx_extensions.quadrature import sampled_points

from .context import PointTabulation
from .finite_elements.tables import quadrature_tables
from .tensors import size


def chart_of(piece, site, value):
    def chart(point):
        at = site.at({piece.reference_cell: point})
        return jnp.real(value(piece.parameterisation, at=at))

    return chart


def side_reference(side, site, value):
    source = side.source
    slot = site.slot(source)
    parent_cell, inclusion = side.entries[slot]
    point = site.points[source]
    if isinstance(source, Mesh):
        reference = site.require_reference("Physical side-map inversion")
        chart = chart_of(source[slot], site, value)
        point = reference.reference_point(chart, point, source.dimension)
    at = site.at({inclusion.parameter_domain: point})
    target = jnp.real(value(inclusion.parameterisation, at=at))
    return slot, parent_cell, inclusion, point, target


def pullback_site(mapping, bindings, site, value):
    if isinstance(mapping, SideMap):
        _, cell, _, _, point = side_reference(mapping, site, value)
        parent = cell.parent
        if isinstance(parent, Mesh):
            point = chart_of(cell, site, value)(point)
        return site.at({parent: point}, cells={parent: cell.cell_slot})
    if isinstance(mapping, CellMap):
        parent = mapping.parent
        if isinstance(parent, AbstractTopology):
            cell = mapping.reference_cell
            tables = {parent: site.tabulations[cell]} if cell in site.tabulations else None
            return site.at(
                {parent: site.points[cell]}, cells={parent: mapping.cell_slot}, tabulations=tables
            )
        point = jnp.real(value(mapping.parameterisation))
        return site.at({parent: point}, cells={parent: mapping.cell_slot})
    point = jnp.real(value(mapping.parameterisation))
    if (source := sampled_points(mapping)) is not None:
        points, q, cell = source
        tables = quadrature_tables(points, cell, bindings, size(points.value_shape[0], bindings))
        if tables:
            rows = {key: data[bindings[q]] for key, data in tables.items()}
            return site.at({cell: point}, tabulations={cell: PointTabulation(point, rows)})
    return site.at({mapping.ambient_domain: point})
