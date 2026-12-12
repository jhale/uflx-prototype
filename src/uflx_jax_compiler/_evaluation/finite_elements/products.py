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
    Form,
    Function,
    Gradient,
    Product,
    PullBack,
    TensorProductSpace,
    ValueSpace,
    unconjugated_space,
)
from uflx.typing import MappedFunctionSpace
from uflx_basix._layout import (
    check_coefficient_shape,
    coefficient_shape,
    factor_leaves,
    unpack_components,
)
from uflx_extensions.quadrature import sampled_quadrature

from . import as_basix_space


def basis_size(space):
    shape = coefficient_shape(factor_leaves(space), as_basix_space)
    return None if shape is None else prod(shape)


def _factor_sites(space, site):
    """Walk leaves in coefficient order while preserving grouped sampling domains."""
    space = unconjugated_space(space)
    if isinstance(space, TensorProductSpace):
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
    rows = [None if isinstance(f, ValueSpace) else _basis_rows(f, at, bindings) for f, at in leaves]

    def contract(tables):
        value = coefficients
        for factor, basis in zip(factors, tables, strict=True):
            if basis is not None:
                value = jnp.tensordot(value, basis, axes=(0, 0))
            else:
                value = unpack_components(factor, jnp.moveaxis(value, 0, -1))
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


def _is_slot_product(expr, slots):
    remaining = set(slots)
    pending = [expr]
    while pending:
        term = pending.pop()
        if isinstance(term, Product):
            pending.extend((term.first, term.second))
        elif term in remaining:
            remaining.remove(term)
        else:
            return False
    return not remaining


def reference_contraction(form, inputs):
    """Trace iterated reference quadrature of scalar tensor-product form slots."""
    if not isinstance(form, Form) or not form.arguments:
        return None
    expr = form.expression
    rules = {}
    while (sample := sampled_quadrature(expr, inputs)) is not None:
        expr, cell, points, weights = sample
        if cell in rules:
            return None
        rules[cell] = points, weights
    if len(rules) < 2 or not _is_slot_product(expr, form.arguments):
        return None

    # Quadrature labels follow integral order. DOF labels follow slot and space order.
    columns = {cell: [] for cell in rules}
    output_shape = []
    next_axis = len(rules)
    for arg in form.arguments:
        if not isinstance(arg, Function) or not isinstance(arg.space, TensorProductSpace):
            return None
        spaces = tuple(factor_leaves(arg.space))
        if len(spaces) != len(rules) or {s.domain for s in spaces} != rules.keys():
            return None
        for space in spaces:
            if (
                as_basix_space(space) is not space
                or space.value_shape
                or space.scalar_type != "real"
            ):
                return None
            columns[space.domain].append((space.element_data[0], next_axis))
            next_axis += 1
        output_shape.append(prod(s.num_dofs for s in spaces))
    dof_axes = tuple(range(len(rules), next_axis))

    def contract(bindings, read):
        from .tables import quadrature_tables
        from .tabulation import tabulate_rows

        operands = []
        for q, (cell, (points, weights)) in enumerate(rules.items()):
            w = jnp.asarray(read(weights))
            operands.extend((w, (q,)))
            rows = quadrature_tables(points, cell, bindings, len(w))
            for element, dof in columns[cell]:
                if element not in rows:
                    rows[element] = jax.vmap(lambda x: tabulate_rows(element, x, 0))(read(points))
                basis = rows[element][:, 0, :, 0].astype(float)
                operands.extend((basis, (q, dof)))
        tensor = jnp.einsum(*operands, dof_axes)
        # Materialize the row-major DOFs for the C array ABI. EmitC cannot
        # return the memref.collapse_shape view produced by a bare reshape.
        dofs = jnp.arange(tensor.size, dtype=jnp.int32).reshape(output_shape)
        return jnp.take(tensor, dofs, mode="clip")

    return contract
