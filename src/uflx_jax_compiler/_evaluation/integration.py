# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Evaluate and integrate samples on reference cells."""

import jax
import jax.numpy as jnp

from uflx import nodes
from uflx._src.extension import is_coordinate_domain, is_statically_empty_sum
from uflx._src.nodes.structure import dependencies_without_labels
from uflx.geometry import coordinate_shape, intrinsic_dimension
from uflx_extensions.quadrature import measure_factors

from . import product_domains, tensors
from .context import BoundExpression
from .finite_elements.tables import quadrature_tables


def needs_eager_samples(node, bindings):
    """A mapped predicate would trace both branches, including an unused binding."""
    pending = [node]
    seen = set()

    while pending:
        node = pending.pop()
        if node in seen:
            continue

        seen.add(node)

        binding = bindings.get(node)
        if isinstance(binding, BoundExpression):
            if not binding.is_basis_field:
                return True
        elif isinstance(node, (nodes.Conditional, nodes.Form)):
            return True
        elif isinstance(node, nodes.Function):
            # A supplied expression or per-cell field may introduce its own conditional.
            field = bindings.get(node, bindings.get(f"coefficients:{node.label}"))
            if isinstance(field, (nodes.AbstractExpression, dict)):
                return True
        elif not is_statically_empty_sum(node):
            pending.extend(reversed(dependencies_without_labels(node)))

    return False


def integrate(integral, bindings, read, arguments, site):
    """Sample a reference integrand and reduce its leading quadrature axis."""
    domain = integral.integration_domain
    if isinstance(domain, tuple) or (
        isinstance(domain, nodes.Mesh) and integral.domain is not None
    ):
        return sum(
            _integrate_cell(integral, cells, bindings, read, arguments, site)
            for cells in product_domains.cell_choices(domain)
        )

    if not is_coordinate_domain(domain):
        raise ValueError("Physical mesh integration requires lowering before tracing")

    return _integrate_cell(integral, domain, bindings, read, arguments, site)


def _integrate_cell(integral, cell, bindings, read, arguments, site):
    domain = product_domains.sources(cell)
    expr = integral.expression
    rule = bindings.get((integral, domain), bindings.get(integral))
    product_cell = isinstance(cell, tuple | nodes.CellMap)

    def sample_site(point, rows):
        if product_cell:
            local, volume = product_domains.sample_product(cell, point, site, read, measure=True)
        else:
            at_point = {domain: dict(zip(tables, rows, strict=True))} if tables else None
            local, volume = site.at({domain: point}, tabulations=at_point), 1

        return product_domains.integrand_site(integral, site, local), volume

    tables = {}

    if rule is None:
        if intrinsic_dimension(domain):
            raise ValueError("supply an explicit quadrature rule for each integral", integral)

        at, volume = sample_site(jnp.empty(coordinate_shape(domain)), ())
        return read(expr, arguments, at=at) * volume

    points, weights = rule
    points, weights = jnp.asarray(points), jnp.asarray(weights)

    weight_dtype = integral.dtype
    if weight_dtype is not None and weight_dtype.kind == "c" and not jnp.iscomplexobj(weights):
        weight_dtype = jnp.finfo(weight_dtype).dtype

    tensors.check_dtype(weights, weight_dtype, integral)

    if weights.ndim != 1 or points.shape != (weights.size, *coordinate_shape(domain)):
        raise ValueError("quadrature needs one reference point per weight", integral)

    tables = (
        {}
        if isinstance(cell, tuple)
        else quadrature_tables(integral, domain, bindings, weights.size)
    )

    if not weights.size:
        return jnp.zeros(tensors.shape(integral, bindings), dtype=tensors.dtype(integral))

    factors = None if expr in bindings else measure_factors(expr)

    def sample(point, *rows):
        at, volume = sample_site(point, rows)
        if product_cell:
            return read(expr, arguments, at=at), volume

        if factors is None:
            return read(expr, arguments, at=at)

        value, density = factors
        return read(value, arguments, at=at), read(density, (), at=at)

    if not isinstance(points, jax.core.Tracer) and needs_eager_samples(expr, bindings):
        # Keep concrete predicates concrete, including when a sample also returns a density.
        rows = [sample(*row) for row in zip(points, *tables.values(), strict=True)]
        samples = jax.tree.map(lambda *values: jnp.stack(values), *rows)
    else:
        samples = jax.vmap(sample)(points, *tables.values())

    if product_cell or factors is not None:
        samples, densities = samples
        scalar_dtype = jnp.result_type(samples, densities)
        tensors.check_dtype(jnp.empty((), scalar_dtype), integral.dtype, integral)
        weights = weights * densities
    else:
        tensors.check_dtype(samples, integral.dtype, integral)

    return jnp.tensordot(weights, samples, axes=1)
