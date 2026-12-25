# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Tabulate an ordered tensor product from the bases of its factors."""

from math import prod

import jax
import jax.numpy as jnp

from uflx import nodes, protocols
from uflx.forms import function
from uflx.nodes import unconjugated_space
from uflx_basix._layout import (
    check_coefficient_shape,
    coefficient_shape,
    factor_leaves,
)

from . import as_basix_space


def as_product_space(space):
    """Find the product basis before any physical transformation."""
    space = unconjugated_space(space)
    if isinstance(space, protocols.MappedFunctionSpace):
        space = unconjugated_space(space.reference_space)
    return space if isinstance(space, nodes.TensorProductSpace) else None


def basis_size(space):
    product = as_product_space(space)
    if product is None:
        ref = as_basix_space(space)
        return None if ref is None else ref.num_dofs
    shape = coefficient_shape(factor_leaves(product), as_basix_space)
    if shape is None:
        return None
    cells = (
        len(space.domain.topology.cell_types)
        if isinstance(space.domain, nodes.Mesh) and isinstance(product.domain, tuple)
        else 1
    )
    return cells * prod(shape)


def cell_value(field, data, site, bindings, read, *, gradient=False):
    """Restrict the topology's coefficients and coordinates to one product cell."""
    from ..product_domains import sample_product

    space = as_product_space(field.space)
    topology = field.domain
    if isinstance(space.domain, tuple):
        count = len(topology.cell_types)
        if count > 1:
            data = jnp.asarray(data).reshape(count, basis_size(space))[site.slot(topology)]
        site, _ = sample_product(space.domain, site.points[topology], site, read)
    return coefficient_value(space, data, site, bindings, gradient=gradient)


def _factor_sites(space, site):
    """Walk leaves in coefficient order while preserving grouped sampling domains."""
    space = unconjugated_space(space)
    if isinstance(space, nodes.TensorProductSpace):
        spatial_count = sum(f.domain is not None for f in space.factors)
        sites = iter(site.factors[space.domain]) if spatial_count >= 2 else None
        for f in space.factors:
            local = next(sites) if sites is not None and f.domain is not None else site
            yield from _factor_sites(f, local)
    else:
        yield space, site


def _basis_rows(space, site, bindings, *, gradient=False):
    from ..semantics import evaluate
    from .fields import _basis_field

    ref = as_basix_space(space)
    dofs = ref.cell_dofs[site.slot(space.domain)]
    slot_axis = jnp.arange(dofs.start, dofs.stop)
    if not gradient and not isinstance(space, protocols.MappedFunctionSpace):
        return jax.vmap(lambda i: _basis_field(ref, i, False).request(site, ()))(slot_axis)

    field = function(space, ("uflx_jax_compiler.product_factor", space))
    expression = nodes.Gradient(field, space.domain) if gradient else field
    if isinstance(space, protocols.MappedFunctionSpace):
        from uflx._src.passes.lowering import lower_spatial

        mesh = space.domain
        if mesh not in site.cells:
            raise ValueError("sample a physical finite-element factor using its cell handle")
        expression = lower_spatial(nodes.PullBack(expression, mesh[site.slot(mesh)]))

    def row(i):
        return evaluate(expression, bindings | {field: _basis_field(ref, i, False)}, site)

    return jax.vmap(row)(slot_axis)


def coefficient_value(space, data, site, bindings, *, gradient=False):
    leaves = tuple(_factor_sites(space, site))
    factors = tuple(f for f, _ in leaves)
    shape = coefficient_shape(factors, as_basix_space)
    coefficients = jnp.asarray(data)
    expanded = tuple(
        n
        for f, size in zip(factors, shape, strict=True)
        for n in (f.value_shape if isinstance(f, nodes.ValueSpace) else (size,))
    )
    if coefficients.shape != expanded:
        check_coefficient_shape(coefficients.shape, shape)

    # Restrict before contraction so inactive cells with missing data cannot
    # contaminate the selected cell through zero times NaN.
    def local(f, at):
        ref = as_basix_space(f)
        if ref is None:
            return slice(None)
        dofs = ref.cell_dofs[at.slot(f.domain)]
        return slice(dofs.start, dofs.stop)

    coefficients = coefficients.reshape(shape)[tuple(local(f, at) for f, at in leaves)]
    rows = [
        None if isinstance(f, nodes.ValueSpace) else _basis_rows(f, at, bindings)
        for f, at in leaves
    ]

    def contract(tables):
        value = coefficients
        for factor, basis in zip(factors, tables, strict=True):
            if basis is not None:
                value = jnp.tensordot(value, basis, axes=(0, 0))
            else:
                value = jnp.moveaxis(value, 0, -1).reshape((*value.shape[1:], *factor.value_shape))
        return value

    if not gradient:
        return contract(rows)
    derivatives = []
    value_rank = 0
    for i, (factor, at) in enumerate(leaves):
        value_rank += len(factor.value_shape)
        if factor.domain is not None:
            tables = rows.copy()
            tables[i] = _basis_rows(factor, at, bindings, gradient=True)
            derivatives.append(jnp.moveaxis(contract(tables), value_rank, -1))
    return jnp.concatenate(derivatives, axis=-1)
