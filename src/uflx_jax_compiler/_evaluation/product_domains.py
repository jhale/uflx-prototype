# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Sample ordered factors separately, including repeated uses of one mesh."""

from itertools import product
from math import prod

import jax
import jax.numpy as jnp

from uflx import nodes
from uflx._src.extension import is_coordinate_domain
from uflx.geometry import ambient_dimension, coordinate_shape, density


def cell_choices(domain):
    """Enumerate local cell combinations, retaining the domain's nesting."""
    if isinstance(domain, tuple):
        return product(*(cell_choices(d) for d in domain))

    return iter(domain) if isinstance(domain, nodes.Mesh | nodes.AbstractTopology) else (domain,)


def sources(cells):
    if isinstance(cells, tuple):
        return tuple(map(sources, cells))

    return cells.source if isinstance(cells, nodes.CellMap) else cells


def targets(cells):
    if isinstance(cells, tuple):
        return tuple(map(targets, cells))

    return cells.target if isinstance(cells, nodes.CellMap) else cells


def is_product_location(key):
    if isinstance(key, tuple):
        return len(key) >= 2 and all(is_product_location(k) for k in key)

    return isinstance(
        key, nodes.Mesh | nodes.AbstractTopology | nodes.CellMap
    ) or is_coordinate_domain(key)


def flat_point(value, domain):
    """Accept an ordered tuple of factor points or a packed coordinate vector."""
    if isinstance(domain, tuple) and isinstance(value, tuple):
        return jnp.concatenate(tuple(flat_point(v, d) for v, d in zip(value, domain, strict=True)))

    point = jnp.asarray(value, dtype=float)
    if point.shape == coordinate_shape(domain):
        return point.reshape(-1)

    point = jnp.atleast_1d(point)
    if point.shape != (ambient_dimension(domain),):
        raise ValueError("point shape differs from its coordinate domain")

    return point


def _product_site(domain, sites, site):
    coords = [jnp.ravel(local.points[factor]) for factor, local in zip(domain, sites, strict=True)]
    return site.at({domain: jnp.concatenate(coords)}, factors={domain: sites})


def map_factor_site(domain, factor, source, site, transform):
    """Apply a map to one local site and carry its siblings through unchanged."""
    if domain == factor:
        return transform(site)

    if isinstance(domain, tuple):
        sites = tuple(
            map_factor_site(d, factor, s, local, transform)
            for d, s, local in zip(domain, source, site.factors[source], strict=True)
        )
        return _product_site(domain, sites, site)

    return site


def integrand_site(integral, outer, inner):
    """Insert the integrated factor at its original place in the product."""
    if integral.domain is None:
        return inner

    def leaves(domain, site):
        if isinstance(domain, tuple):
            for factor, local in zip(domain, site.factors[domain], strict=True):
                yield from leaves(factor, local)
        else:
            yield site

    remaining = leaves(integral.domain, outer)

    def restore(domain):
        if domain == integral.integration_domain:
            return inner

        if isinstance(domain, tuple):
            return _product_site(domain, tuple(map(restore, domain)), outer)

        return next(remaining)

    return restore(integral.expression.domain)


def sample_product(cells, point, site, read, *, measure=False):
    """Keep distinct factor sites and multiply their induced volume densities."""
    if isinstance(cells, tuple):
        domain = targets(cells)
        sites, weights = [], []
        start = 0

        for cell in cells:
            stop = start + ambient_dimension(sources(cell))
            local, weight = sample_product(cell, point[start:stop], site, read, measure=measure)
            sites.append(local)
            weights.append(weight)
            start = stop

        return _product_site(domain, sites, site), prod(weights)

    if not isinstance(cells, nodes.CellMap):
        return site.at({cells: point.reshape(coordinate_shape(cells))}), 1

    parent = cells.target
    at = site.at({cells.source: point}, cells={parent: cells.cell_slot})

    if isinstance(parent, nodes.Mesh):
        from uflx._src.passes.lowering import lower_spatial

        physical = read(lower_spatial(cells.parameterisation), at=at)
        weight = read(lower_spatial(density(cells)), at=at) if measure else 1
        return at.at({parent: physical}), weight

    return at.at({parent: point}), 1


def stop_point_gradients(site):
    """Stop coordinate derivatives in predicates, including each factor's local coordinates."""
    points = {d: jax.lax.stop_gradient(p) for d, p in site.points.items()}
    factors = {
        domain: tuple(stop_point_gradients(local) for local in locals_)
        for domain, locals_ in site.factors.items()
    }

    return site.at(points, tabulations=site.tabulations, factors=factors)
