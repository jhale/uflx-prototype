# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Finite-element tabulation for the JAX backend."""

from dataclasses import dataclass
from math import comb

import jax
import jax.numpy as jnp
import numpy as np

from uflx.algorithms import substitute_values
from uflx.nodes import (
    AbstractExpression,
    AbstractTopology,
    CellMap,
    ConjugateSpace,
    Function,
    Gradient,
    PullBack,
    ReferenceValue,
    TensorProductSpace,
)

from ..components import ComponentSelector
from ..context import BoundExpression, lookup
from . import as_basix_space, basix, is_basix_basis

if basix is not None:
    from uflx_basix.basis import derivative_rows
    from uflx_basix.spaces import _dof_offsets

    from .tabulation import tabulate_rows


@dataclass(frozen=True, kw_only=True)
class _BlockedBasis(BoundExpression):
    column: jax.Array
    selector: ComponentSelector


def has_vector_basis(bindings):
    """Whether the current lexical scope binds a one-hot vector argument."""
    return any(
        isinstance(v, _BlockedBasis) and v.selector.component is not None for v in bindings.values()
    )


def _blocked_basis(space, column, component):
    selector = (jnp.asarray(space.block_components) == component).reshape(space.value_shape)
    scalar_dtype = complex if space.scalar_type == "complex" else float

    def read(site, slots, _transform=None):
        data = space.element_data[site.slot(space.domain)]
        rows = _basis_rows(data, space.domain, site, 0)
        return (rows[0, column, 0] * selector).astype(scalar_dtype)

    one_hot = len(space.block_shape) == 1 and space.block_components == tuple(
        range(space.block_size)
    )
    return _BlockedBasis(
        space,
        read,
        is_basis_field=True,
        column=column,
        selector=ComponentSelector(selector, component if one_hot else None),
    )


def _basis_field(space, dof, whole_axis):
    scalar_dtype = complex if space.scalar_type == "complex" else float

    def read(site, slots, _transform=None):
        slot = site.slot(space.domain)
        cell_dofs = space.cell_dofs[slot]
        local = dof if whole_axis else dof - cell_dofs.start
        basis = _basis_rows(space.element_data[slot], space.domain, site, 0)[0]

        if space.block_shape:
            column, component = space._split_local_dof(local)
            value = basis[column, 0] * (jnp.asarray(space.block_components) == component)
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
    from .products import basis_size

    unwrapped = tuple(s.space if isinstance(s, ConjugateSpace) else s for s in members)
    if any(isinstance(s, TensorProductSpace) for s in unwrapped):
        if any(
            not isinstance(s, TensorProductSpace) and as_basix_space(s) is None for s in unwrapped
        ):
            return None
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

        return (sum(sizes),), product_basis
    spaces = tuple(as_basix_space(s) for s in members)
    if None in spaces:
        return None

    offsets = _dof_offsets(spaces)

    whole_axis = len(spaces) == 1 and len(spaces[0].cell_dofs) == 1

    if whole_axis and spaces[0].block_shape:
        space = spaces[0]

        def blocked_basis(column, component):
            return jax.tree.unflatten(structure, [_blocked_basis(space, column, component)])

        return (space.element(0).dim, space.block_size), blocked_basis

    def basis(dof):
        fields = tuple(
            _basis_field(space, dof - start, whole_axis)
            for space, start in zip(spaces, offsets[:-1], strict=True)
        )
        return jax.tree.unflatten(structure, fields)

    return (offsets[-1],), basis


def tabulated_gradient(gradient, bindings, site, read, *, separate_components=False):
    """Contract native reference derivative rows with the usual field DOFs or form slot."""
    domain = gradient.domain
    field = gradient
    order = 0
    while isinstance(field, Gradient) and field.domain == domain:
        field = field.expression
        order += 1

    field_site = site
    field_domain = domain
    if (
        isinstance(field, PullBack)
        and isinstance(field.map, CellMap)
        and isinstance(field.map.parent, AbstractTopology)
        and field.map.reference_cell == domain
    ):
        field_domain = field.map.parent
        field_site = site.same_point(
            domain, field_domain, cells={field_domain: field.map.cell_slot}
        )
        field = field.expression

    slot = field_site.slot(field_domain)
    leaf = field.expression if isinstance(field, ReferenceValue) else field

    binding = None
    if isinstance(leaf, Function) and as_basix_space(leaf.space) is not None:
        binding = lookup(bindings, leaf, f"coefficients:{leaf.label}")
        if isinstance(binding, BoundExpression) and not binding.is_basis_field:
            from uflx._src.passes.lowering import lower_spatial

            def differentiate(operand):
                return lower_spatial(substitute_values(gradient, {leaf: operand}))

            return (yield binding.request(site, (), differentiate))
        if callable(binding) or isinstance(binding, AbstractExpression):
            raise ValueError(
                "Spatial derivative of a supplied field requires an explicit derivative"
            )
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
    rows = field_site.tabulations.get(field_domain, {}).get((data, order))
    if rows is None:
        rows = _basis_rows(data, field_domain, field_site, order)
    indices = derivative_rows(dim, order)

    if (
        separate_components
        and isinstance(binding, _BlockedBasis)
        and (isinstance(field, ReferenceValue) or leaf.mapped_space is None)
    ):
        derivatives = rows[np.asarray(indices, dtype=np.intp), binding.column, 0]
        return binding.selector, derivatives.astype(float).reshape((dim,) * order)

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
    if isinstance(coefficients, AbstractExpression):
        return read(coefficients)
    if callable(coefficients):
        # A form slot may supply a field directly on the reference cell.
        return jnp.asarray(coefficients(site.points[space.domain]))

    slot = site.slot(space.domain)
    local = _cell_coefficients(space, slot, coefficients)
    basis = _basis_rows(space.element_data[slot], space.domain, site, 0)[0]
    if space.block_shape:
        packed = basis[:, 0] @ local.reshape(-1, space.block_size)
        if space.symmetry:
            packed = packed[np.asarray(space.block_components)]
        return packed.reshape(space.block_shape)
    return (local @ basis).reshape(space.value_shape)


def _cell_coefficients(space, slot, coefficients):
    values = jnp.asarray(coefficients)
    dofs = space.cell_dofs[slot]
    if space.block_shape:
        flat_shape = (space.num_dofs,)
        components = (space.block_size,) if space.symmetry else space.block_shape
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
