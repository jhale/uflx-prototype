# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Evaluate and integrate samples on reference cells."""

import jax
import jax.numpy as jnp

from uflx.nodes import AbstractCoordinateDomain, Product

from . import tensors
from .context import PointTabulation
from .finite_elements.tables import quadrature_tables


def quadrature_sum(result, cell, rule, integrand, product, site, bindings, value):
    """Evaluate reference samples and reduce their leading quadrature axis."""
    points, weights = rule
    points, weights = jnp.asarray(points), jnp.asarray(weights)
    tensors.check_dtype(weights, result.dtype, result)
    if weights.ndim != 1 or points.shape != (weights.size, cell.dimension):
        raise ValueError("quadrature needs one reference point per weight", result)
    tables = quadrature_tables(result, cell, bindings, weights.size)
    if not weights.size:
        return jnp.zeros(tensors.shape(result, bindings), dtype=tensors.dtype(result))

    factorized = (
        bool(tables)
        and isinstance(product, Product)
        and not (product.value_shape or product.free_indices or product.argument_spaces)
    )

    def sample(point, *rows):
        at_point = (
            {cell: PointTabulation(point, dict(zip(tables, rows, strict=True)))} if tables else None
        )
        at = site.at({cell: point}, tabulations=at_point)
        if factorized:
            return value(product.first, at=at), value(product.second, at=at)
        return integrand(at)

    samples = jax.vmap(sample)(points, *tables.values())
    if factorized:
        # vmap over independent test/trial slots turns this dot into a
        # matrix product without forming a (test, trial, point) array.
        left, right = samples
        tensors.check_dtype(left, result.dtype, result)
        tensors.check_dtype(right, result.dtype, result)
        return jnp.dot(left, weights * right)
    tensors.check_dtype(samples, result.dtype, result)
    return jnp.tensordot(weights, samples, axes=1)


def integrate(integral, bindings, fn, site, value):
    domain = integral.integration_domain

    def on_reference_cell(cell, integrand):
        rule = bindings.get((integral, cell), bindings.get(integral))
        if rule is None:
            if cell.dimension:
                raise ValueError("supply an explicit quadrature rule for each integral", integral)
            return integrand(site.at({cell: jnp.empty((0,))}))
        return quadrature_sum(
            integral,
            cell,
            rule,
            integrand,
            integral.expression if cell == domain else None,
            site,
            bindings,
            value,
        )

    if isinstance(domain, AbstractCoordinateDomain):
        return on_reference_cell(domain, fn)

    reference = site.require_reference("Physical mesh integration")
    return reference.integrate_mesh(domain, fn, site, value, on_reference_cell)
