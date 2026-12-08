# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Evaluate and integrate samples on reference cells."""

import jax
import jax.numpy as jnp

from uflx.nodes import AbstractCoordinateDomain
from uflx_extensions.quadrature import measure_factors

from . import tensors
from .finite_elements.tables import quadrature_tables


def integrate(integral, bindings, read, arguments, site):
    """Sample a reference integrand and reduce its leading quadrature axis."""
    domain = integral.integration_domain
    expr = integral.expression
    if not isinstance(domain, AbstractCoordinateDomain):
        raise ValueError("Physical mesh integration requires lowering before tracing")

    rule = bindings.get((integral, domain), bindings.get(integral))
    if rule is None:
        if domain.dimension:
            raise ValueError("supply an explicit quadrature rule for each integral", integral)
        return read(expr, arguments, at=site.at({domain: jnp.empty((0,))}))

    points, weights = rule
    points, weights = jnp.asarray(points), jnp.asarray(weights)

    weight_dtype = integral.dtype
    if weight_dtype is not None and weight_dtype.kind == "c" and not jnp.iscomplexobj(weights):
        weight_dtype = jnp.finfo(weight_dtype).dtype
    tensors.check_dtype(weights, weight_dtype, integral)
    if weights.ndim != 1 or points.shape != (weights.size, domain.dimension):
        raise ValueError("quadrature needs one reference point per weight", integral)

    tables = quadrature_tables(integral, domain, bindings, weights.size)
    if not weights.size:
        return jnp.zeros(tensors.shape(integral, bindings), dtype=tensors.dtype(integral))

    factors = None if expr in bindings else measure_factors(expr)

    def sample(point, *rows):
        at_point = {domain: dict(zip(tables, rows, strict=True))} if tables else None
        at = site.at({domain: point}, tabulations=at_point)
        if factors is None:
            return read(expr, arguments, at=at)
        value, density = factors
        return read(value, arguments, at=at), read(density, (), at=at)

    samples = jax.vmap(sample)(points, *tables.values())
    if factors is not None:
        samples, densities = samples
        scalar_dtype = jnp.result_type(samples, densities)
        tensors.check_dtype(jnp.empty((), scalar_dtype), integral.dtype, integral)
        weights = weights * densities
    else:
        tensors.check_dtype(samples, integral.dtype, integral)

    return jnp.tensordot(weights, samples, axes=1)
