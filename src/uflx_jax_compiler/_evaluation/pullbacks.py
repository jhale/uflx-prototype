# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Numerical evaluation of field pull-backs."""

import jax.numpy as jnp

from uflx import nodes
from uflx_extensions.quadrature import sampled_points

from .finite_elements.tables import quadrature_tables
from .product_domains import sample_product
from .tensors import size


def pullback_site(mapping, bindings, site, value):
    if isinstance(mapping, nodes.DomainMap) and mapping.is_cell:
        parent = mapping.target
        if isinstance(parent, nodes.AbstractTopology):
            return site.same_point(mapping.source, parent, cells={parent: mapping.cell_slot})

        point = jnp.real(value(mapping.parameterisation, at=site))
        return site.at({parent: point}, cells={parent: mapping.cell_slot})

    point = jnp.real(value(mapping.parameterisation, at=site))

    if (source := sampled_points(mapping)) is not None:
        points, q, cell = source
        rows = quadrature_tables(
            points, cell, bindings, size(points.value_shape[0], bindings), point_index=bindings[q]
        )

        if rows:
            return site.at({cell: point}, tabulations={cell: rows})

    if isinstance(mapping.target, tuple):
        at, _ = sample_product(mapping.target, point, site, value)
        return at

    return site.at({mapping.target: point})
