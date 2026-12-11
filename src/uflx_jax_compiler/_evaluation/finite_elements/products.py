# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Tabulate an ordered tensor product from the bases of its factors."""

from math import prod

import jax
import jax.numpy as jnp

from uflx.forms import function
from uflx.nodes import (
    ConjugateSpace,
    EuclideanSpace,
    Gradient,
    PullBack,
    SymmetricSpace,
    TensorProductSpace,
)
from uflx.typing import MappedFunctionSpace
from uflx_basix._layout import (
    check_coefficient_shape,
    coefficient_shape,
    component_indices,
    factor_leaves,
)

from . import as_basix_space


def basis_size(space):
    shape = coefficient_shape(factor_leaves(space), as_basix_space)
    return None if shape is None else prod(shape)


def _factor_sites(space, site):
    """Walk leaves in coefficient order while preserving grouped sampling domains."""
    if isinstance(space, ConjugateSpace):
        yield from _factor_sites(space.space, site)
    elif isinstance(space, TensorProductSpace):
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
    slot_axis = jnp.arange(ref.num_dofs)
    if not gradient and not isinstance(space, MappedFunctionSpace):
        return jax.vmap(lambda i: _basis_field(ref, i, False).request(site, ()))(slot_axis)

    field = function(space, ("uflx_jax_compiler.product_factor", space))
    expression = Gradient(field, space.domain) if gradient else field
    if isinstance(space, MappedFunctionSpace):
        from uflx._src.passes.lowering import lower_spatial

        mesh = space.domain
        if mesh not in site.cells:
            raise ValueError("sample a physical finite-element factor using its cell handle")
        expression = lower_spatial(PullBack(expression, mesh[site.slot(mesh)]))

    def row(i):
        return evaluate(expression, bindings | {field: _basis_field(ref, i, False)}, site)

    return jax.vmap(row)(slot_axis)


def coefficient_value(space, data, site, bindings, *, gradient=False):
    leaves = tuple(_factor_sites(space, site))
    factors = tuple(f for f, _ in leaves)
    shape = coefficient_shape(factors, as_basix_space)
    coefficients = jnp.asarray(data)
    check_coefficient_shape(coefficients.shape, shape)
    coefficients = coefficients.reshape(shape)
    rows = [
        None if isinstance(f, EuclideanSpace | SymmetricSpace) else _basis_rows(f, at, bindings)
        for f, at in leaves
    ]

    def contract(tables):
        value = coefficients
        for factor, basis in zip(factors, tables, strict=True):
            if basis is not None:
                value = jnp.tensordot(value, basis, axes=(0, 0))
            else:
                value = jnp.moveaxis(value, 0, -1)
                if isinstance(factor, SymmetricSpace):
                    value = jnp.take(value, component_indices(factor.value_shape, True), axis=-1)
                else:
                    value = value.reshape(value.shape[:-1] + factor.value_shape)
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
