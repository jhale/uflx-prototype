# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Finite-element tabulation for the JAX backend."""

from math import comb, prod

import jax
import jax.numpy as jnp
import numpy as np

from uflx import nodes
from uflx._src.extension import coefficient_space
from uflx.binding import value_substitution

from ..context import BoundExpression, lookup
from . import as_basix_space, basix, is_basix_basis

if basix is not None:
    from uflx_basix.basis import derivative_rows
    from uflx_basix.spaces import element_and_value

    from .tabulation import tabulate_rows


def _basis_field(space, dof, whole_axis):
    scalar_dtype = complex if space.scalar_type == "complex" else float

    def read(site, slots, _transform=None):
        slot = site.slot(space.domain)
        cell_dofs = space.cell_dofs[slot]
        local = dof if whole_axis else dof - cell_dofs.start
        basis = _basis_rows(space.element_data[slot], space.domain, site, 0)[0]

        value = basis[local]

        if not whole_axis:
            active = (local >= 0) & (local < len(cell_dofs))
            value = jnp.where(active, value, 0)

        return value.reshape(space.value_shape).astype(scalar_dtype)

    return BoundExpression(space, read, is_basis_field=True)


def _member_basis(space, size, dof, single):
    native, value = element_and_value(space) if basix is not None else (None, None)
    if native is None:
        return (jnp.arange(size) == dof).astype(float)

    whole = single and len(native.cell_dofs) == 1

    if value is None:
        return _basis_field(native, dof, whole)

    # Select one basis vector from each factor instead of contracting a
    # square identity matrix with the scalar basis at every sample.
    width = prod(value.value_shape)
    row, component = divmod(dof, width)
    scalar = _basis_field(native, row, whole)
    vector = (jnp.arange(width) == component).reshape(value.value_shape)

    def read(site, slots, _transform=None):
        return scalar.request(site, slots) * vector

    return BoundExpression(space, read, is_basis_field=True)


def local_basis(slot):
    """Return the iteration axes and indexed basis of a Basix form slot."""
    from .products import basis_size

    members, structure = jax.tree.flatten(slot)
    sizes = tuple(basis_size(s) for s in members)

    if None in sizes:
        return None

    def basis(dof):
        start = 0
        fields = []

        for space, size in zip(members, sizes, strict=True):
            fields.append(_member_basis(space, size, dof - start, len(members) == 1))
            start += size

        return jax.tree.unflatten(structure, fields)

    return sum(sizes), basis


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
        and (isinstance(field.map, nodes.DomainMap) and field.map.is_cell)
        and isinstance(field.map.target, nodes.AbstractTopology)
        and field.map.source == domain
    ):
        field_domain = field.map.target
        field_site = site.same_point(
            domain, field_domain, cells={field_domain: field.map.cell_slot}
        )
        field = field.expression

    slot = field_site.slot(field_domain)
    mapped = coefficient_space(field)
    leaf = field.expression if mapped is not None else field

    space, _ = (
        element_and_value(leaf.space)
        if basix is not None and isinstance(leaf, nodes.Function)
        else (None, None)
    )

    product = mapped is not None and isinstance(
        products.reference_space(mapped), nodes.TensorProductSpace
    )

    if isinstance(leaf, nodes.Function) and (product or space is not None):
        binding = lookup(bindings, leaf, f"coefficients:{leaf.label}")
        if isinstance(binding, BoundExpression) and not binding.is_basis_field:
            from uflx._src.passes.lowering import lower_spatial

            def differentiate(operand):
                return lower_spatial(value_substitution({leaf: operand})(gradient))

            return (yield binding.request(site, (), differentiate))

        if callable(binding) or isinstance(binding, nodes.AbstractExpression):
            raise ValueError(
                "Spatial derivative of a supplied field requires an explicit derivative"
            )

        if product and space is None:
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

    if space is None:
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
    dofs = space.cell_dofs[slot]
    local = jnp.asarray(coefficients).reshape(space.num_dofs)[dofs.start : dofs.stop]
    basis = _basis_rows(space.element_data[slot], space.domain, site, 0)[0]

    return (local @ basis).reshape(space.value_shape)


def basis_value(node, site):
    if site.slot(node.domain) != node.cell_slot:
        return np.zeros(node.value_shape)

    basis = _basis_rows(node.space.element_data[node.cell_slot], node.domain, site, 0)[0]
    return basis.reshape(node.value_shape)
