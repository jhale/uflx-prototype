# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Finite-element tabulation for the JAX backend."""

from math import comb

import jax
import jax.numpy as jnp
import numpy as np

from uflx import nodes
from uflx.binding import substitute_values
from uflx.forms import coefficient_shape

from ..context import BoundExpression, lookup
from . import as_basix_space, basix, is_basix_basis

if basix is not None:
    from uflx_basix._layout import unpack_components
    from uflx_basix.basis import derivative_rows
    from uflx_basix.spaces import _dof_offsets

    from .tabulation import tabulate_rows


def _block_selector(space, component):
    return jnp.asarray(space.block_components) == component


def _basis_field(space, dof, whole_axis):
    scalar_dtype = complex if space.scalar_type == "complex" else float

    def read(site, slots, _transform=None):
        slot = site.slot(space.domain)
        cell_dofs = space.cell_dofs[slot]
        local = dof if whole_axis else dof - cell_dofs.start
        basis = _basis_rows(space.element_data[slot], space.domain, site, 0)[0]

        if space.block_shape:
            column, component = space._split_local_dof(local)
            value = basis[column, 0] * _block_selector(space, component)
        else:
            value = basis[local]

        if not whole_axis:
            active = (local >= 0) & (local < len(cell_dofs))
            value = jnp.where(active, value, 0)
        return value.reshape(space.value_shape).astype(scalar_dtype)

    return BoundExpression(space, read, is_basis_field=True)


def local_basis(slot):
    """Return the iteration axes and indexed basis of a Basix form slot."""
    members, structure = jax.tree.flatten(slot)
    from .products import as_product_space, basis_size

    if any(as_product_space(s) is not None for s in members):
        sizes = tuple(basis_size(s) for s in members)
        if None in sizes:
            return None

        def product_basis(dof):
            start = 0
            values = []
            for size in sizes:
                values.append((jnp.arange(size) + start == dof).astype(float))
                start += size
            return jax.tree.unflatten(structure, values)

        return sum(sizes), product_basis
    spaces = tuple(as_basix_space(s) for s in members)
    if None in spaces:
        return None

    offsets = _dof_offsets(spaces)

    whole_axis = len(spaces) == 1 and len(spaces[0].cell_dofs) == 1

    def basis(dof):
        fields = tuple(
            _basis_field(space, dof - start, whole_axis)
            for space, start in zip(spaces, offsets[:-1], strict=True)
        )
        return jax.tree.unflatten(structure, fields)

    return offsets[-1], basis


def tabulated_gradient(gradient, bindings, site, read):
    """Contract native reference derivative rows with the usual field DOFs or form slot."""
    from . import products

    domain = gradient.domain
    field = gradient
    order = 0
    while isinstance(field, nodes.Gradient) and field.domain == domain:
        field = field.expression
        order += 1

    field_site = site
    field_domain = domain
    if (
        isinstance(field, nodes.PullBack)
        and isinstance(field.map, nodes.CellMap)
        and isinstance(field.map.target, nodes.AbstractTopology)
        and field.map.source == domain
    ):
        field_domain = field.map.target
        field_site = site.same_point(
            domain, field_domain, cells={field_domain: field.map.cell_slot}
        )
        field = field.expression

    slot = field_site.slot(field_domain)
    leaf = field.expression if isinstance(field, nodes.ReferenceValue) else field

    product = (
        isinstance(field, nodes.ReferenceValue)
        and products.as_product_space(field.space) is not None
    )
    if isinstance(leaf, nodes.Function) and (product or as_basix_space(leaf.space) is not None):
        binding = lookup(bindings, leaf, f"coefficients:{leaf.label}")
        if isinstance(binding, BoundExpression) and not binding.is_basis_field:
            from uflx._src.passes.lowering import lower_spatial

            def differentiate(operand):
                return lower_spatial(substitute_values(gradient, {leaf: operand}))

            return (yield binding.request(site, (), differentiate))
        if callable(binding) or isinstance(binding, nodes.AbstractExpression):
            raise ValueError(
                "Spatial derivative of a supplied field requires an explicit derivative"
            )
        if product:
            if order != 1:
                raise ValueError("product bases support first derivatives only")
            return products.cell_value(field, binding, field_site, bindings, read, gradient=True)
    elif is_basix_basis(leaf):
        if slot != leaf.cell_slot:
            return jnp.zeros(gradient.value_shape, dtype=float)
    else:
        raise ValueError(
            f"Spatial derivative of {type(field).__name__} requires lowering before tracing"
        )

    space = as_basix_space(leaf.space)
    data = space.element_data[slot]
    point = field_site.points[field_domain]
    dim = point.shape[0]
    rows = _basis_rows(data, field_domain, field_site, order)
    indices = derivative_rows(dim, order)

    def component(row):
        at = field_site.at({field_domain: point}, tabulations={field_domain: {data: row[None]}})
        return read(field, at=at)

    values = jax.vmap(component)(rows[np.asarray(indices, dtype=np.intp)])
    return jnp.moveaxis(values, 0, -1).reshape((*values.shape[1:], *(dim,) * order))


def _basis_rows(data, domain, site, order):
    rows = site.tabulations.get(domain, {}).get(data)
    if rows is None:
        return tabulate_rows(data, site.points[domain], order)
    if rows.shape[0] < comb(site.points[domain].shape[0] + order, order):
        raise ValueError(f"runtime basis tabulation needs derivatives through order {order}")
    return rows


def field_value(space, coefficients, site, read):
    if isinstance(coefficients, nodes.AbstractExpression):
        return read(coefficients)
    if callable(coefficients):
        # A form slot may supply a field directly on the reference cell.
        return jnp.asarray(coefficients(site.points[space.domain]))

    slot = site.slot(space.domain)
    local = _cell_coefficients(space, slot, coefficients)
    basis = _basis_rows(space.element_data[slot], space.domain, site, 0)[0]
    if space.block_shape:
        packed = basis[:, 0] @ local.reshape(-1, space.block_size)
        return unpack_components(space.block_space, packed)
    return (local @ basis).reshape(space.value_shape)


def _cell_coefficients(space, slot, coefficients):
    values = jnp.asarray(coefficients)
    dofs = space.cell_dofs[slot]
    if space.block_shape:
        flat_shape = (space.num_dofs,)
        components = coefficient_shape(space.block_space)
        nodal_shape = (space.num_dofs // space.block_size, *components)
        if values.shape not in (flat_shape, nodal_shape):
            raise ValueError(
                f"expected coefficient shape {flat_shape} or {nodal_shape} (got {values.shape})"
            )
        values = values.reshape(-1)
    return values[dofs.start : dofs.stop]


def basis_value(node, site):
    if site.slot(node.domain) != node.cell_slot:
        return np.zeros(node.value_shape)

    basis = _basis_rows(node.space.element_data[node.cell_slot], node.domain, site, 0)[0]
    return basis.reshape(node.value_shape)
