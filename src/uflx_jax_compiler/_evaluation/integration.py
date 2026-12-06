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


def quadrature_sum(result, cell, rule, integrand, product, site, bindings, value):
    """Evaluate reference samples and reduce their leading quadrature axis."""
    points, weights = rule
    points, weights = jnp.asarray(points), jnp.asarray(weights)
    weight_dtype = result.dtype
    if weight_dtype is not None and weight_dtype.kind == "c" and not jnp.iscomplexobj(weights):
        weight_dtype = jnp.finfo(weight_dtype).dtype
    tensors.check_dtype(weights, weight_dtype, result)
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
        at_point = {cell: dict(zip(tables, rows, strict=True))} if tables else None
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
    if not isinstance(domain, AbstractCoordinateDomain):
        raise ValueError("Physical mesh integration requires lowering before tracing")
    rule = bindings.get((integral, domain), bindings.get(integral))
    if rule is None:
        if domain.dimension:
            raise ValueError("supply an explicit quadrature rule for each integral", integral)
        return fn(site.at({domain: jnp.empty((0,))}))
    return quadrature_sum(integral, domain, rule, fn, integral.expression, site, bindings, value)
