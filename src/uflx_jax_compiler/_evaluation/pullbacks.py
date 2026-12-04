# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Numerical evaluation of field pull-backs."""

import jax.numpy as jnp

from uflx.nodes import AbstractTopology, CellMap, Mesh, SideMap
from uflx_extensions.quadrature import sampled_points

from .finite_elements.tables import quadrature_tables
from .tensors import size


def pullback_site(mapping, bindings, site, value):
    if isinstance(mapping, SideMap):
        source = mapping.source
        if isinstance(source, Mesh):
            raise ValueError("Physical side-map inversion requires lowering before tracing")
        cell, inclusion = mapping.entries[site.slot(source)]
        at = site.at({inclusion.parameter_domain: site.points[source]})
        point = jnp.real(value(inclusion.parameterisation, at=at))
        parent = cell.parent
        if isinstance(parent, Mesh):
            at = site.at({cell.reference_cell: point})
            point = jnp.real(value(cell.parameterisation, at=at))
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
            return site.at({cell: point}, tabulations={cell: rows})
    return site.at({mapping.ambient_domain: point})
