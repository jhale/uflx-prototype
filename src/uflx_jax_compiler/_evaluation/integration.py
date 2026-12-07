# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Evaluate and integrate samples on reference cells."""

from functools import cache
from math import prod

import jax
import jax.numpy as jnp

from uflx.algorithms import is_statically_empty_sum, occurs_in_values
from uflx.nodes import AbstractCoordinateDomain, IndexSum, Product, Sum
from uflx_extensions.quadrature import sampled_quadrature

from . import tensors
from .context import BoundExpression
from .finite_elements.tables import quadrature_tables


def contract_sampled_quadrature(node, site, bindings, read, needs_eager_samples):
    """Contract tabulated bilinear terms over points and components together."""
    basis = tuple(
        key
        for key, binding in bindings.items()
        if isinstance(binding, BoundExpression) and binding.is_basis_field
    )
    if len(basis) != 2 or node.scalar_type != "real" or node.dtype is not None:
        return None
    sampled = sampled_quadrature(node, bindings)
    if sampled is None:
        return None
    expression, cell, point_source, weight_source = sampled
    if (
        expression.free_indices
        or expression.argument_spaces
        or expression.value_shape
        or tensors.dtype(expression) is not float
        or needs_eager_samples(expression, bindings)
    ):
        return None
    tables = quadrature_tables(
        point_source, cell, bindings, tensors.size(point_source.value_shape[0], bindings)
    )
    if not tables:
        return None

    @cache
    def dependencies(expr):
        return tuple(arg for arg in basis if occurs_in_values(arg, expr))

    @cache
    def terms(expr, scales=(), indices=()):
        # A typed intermediate may round before the outer quadrature reduction.
        if expr.dtype is not None:
            return None
        match expr:
            case Sum(left, right) if not indices:
                a, b = terms(left, scales), terms(right, scales)
                return (a, b) if a is not None and b is not None else None
            case IndexSum(body, bound) if not indices and not is_statically_empty_sum(expr):
                return terms(body, scales, bound)
            case Product(left, right):
                a, b = dependencies(left), dependencies(right)
                if not a and not left.free_indices:
                    return terms(right, (*scales, left), indices)
                if not b and not right.free_indices:
                    return terms(left, (*scales, right), indices)
                if (
                    len(a) == len(b) == 1
                    and a != b
                    and tensors.axes(left, bindings) == tensors.axes(right, bindings)
                    and set(tensors.axes(left, bindings)) == set(indices)
                ):
                    return scales, left, right
        return None

    contractions = terms(expression)
    if contractions is None:
        return None
    points, weights = read(point_source), jnp.asarray(read(weight_source))

    @cache
    def contract(term):
        if len(term) == 2:
            left, right = term
            return contract(left) + contract(right)
        scales, left, right = term

        def sample(point, *rows):
            at = site.at({cell: point}, tabulations={cell: dict(zip(tables, rows, strict=True))})
            return (
                prod(read(scale, at=at) for scale in scales),
                read(left, at=at),
                read(right, at=at),
            )

        scale, lhs, rhs = jax.vmap(sample)(points, *tables.values())
        weight_shape = weights.shape + (1,) * (rhs.ndim - 1)
        rhs = rhs * (weights * scale).reshape(weight_shape)
        with jax.named_scope("quadrature_contraction"):
            return jnp.tensordot(lhs, rhs, axes=lhs.ndim)

    return contract(contractions)


def integrate(integral, bindings, integrand, site):
    """Sample a reference integrand and reduce its leading quadrature axis."""
    domain = integral.integration_domain
    if not isinstance(domain, AbstractCoordinateDomain):
        raise ValueError("Physical mesh integration requires lowering before tracing")
    rule = bindings.get((integral, domain), bindings.get(integral))
    if rule is None:
        if domain.dimension:
            raise ValueError("supply an explicit quadrature rule for each integral", integral)
        return integrand(site.at({domain: jnp.empty((0,))}))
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

    def sample(point, *rows):
        at_point = {domain: dict(zip(tables, rows, strict=True))} if tables else None
        at = site.at({domain: point}, tabulations=at_point)
        return integrand(at)

    samples = jax.vmap(sample)(points, *tables.values())
    tensors.check_dtype(samples, integral.dtype, integral)
    return jnp.tensordot(weights, samples, axes=1)
