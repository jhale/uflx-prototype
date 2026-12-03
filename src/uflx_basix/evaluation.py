# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

"""Symbolic point and integrand evaluation on Basix reference cells."""

from math import comb, prod

import numpy as np

from uflx import nodes
from uflx.algorithms import (
    argument_leaves,
    complete_family,
    derived_indices,
    expression_operands,
    occurs,
    substitute_values,
)
from uflx.arithmetic import real_part
from uflx.geometry import domain_map, euclidean_space, pull_back
from uflx.nodes import AbstractExpression, Form, Index, Integral, ScalarType
from uflx.tensors import component_tensor, indexed, tensor
from uflx_extensions.runtime_arrays import runtime_array

from ._literals import table
from .basis import derivative_rows
from .cells import BasixCell
from .spaces import BasixSpace


def _real_array(data):
    if isinstance(data, AbstractExpression):
        if (
            data.domain is not None
            or data.argument_spaces
            or data.free_indices
            or data.scalar_type != ScalarType.real
        ):
            raise ValueError("operands must be domain-independent real arrays")
        return data
    array = np.asarray(data)
    if np.iscomplexobj(array):
        raise ValueError("operands must be real arrays")
    return table(array)


def _point_map(cell, points, q):
    if not isinstance(cell, BasixCell):
        raise ValueError("point evaluation needs a Basix reference cell")
    if not isinstance(q, Index):
        raise TypeError("expected an index for the point rows")
    if len(points.value_shape) != 2 or points.value_shape[1] != cell.dimension:
        raise ValueError("expected reference points of shape (n, tdim)")
    return domain_map(euclidean_space(0), points[q], cell)


def evaluate_at_points(expression, points, q, *, cell=None):
    """Evaluate a reference-cell expression at points[q], leaving q free.

    Points can be a concrete array or a real UFLx operand of shape (n, tdim).
    Supply the cell explicitly for a domain-independent expression. Other
    free indices and the expression's value shape are preserved.
    """
    cell = expression.domain if cell is None else cell
    mapping = _point_map(cell, _real_array(points), q)
    return Integral(pull_back(expression, mapping), mapping.parameter_domain)


def _argument_uses(body, fields, cell):
    """Match whole derivatives before their operands, only at the integration point."""
    seen = set()
    pending = [body]
    while pending:
        node = pending.pop()
        if node in seen:
            continue
        seen.add(node)
        if node.is_pointwise:
            pending.extend(reversed(expression_operands(node)))
            continue
        leaf = node
        order = 0
        while isinstance(leaf, nodes.Gradient) and leaf.domain == cell:
            leaf = leaf.expression
            order += 1
        slot = 0
        if (
            isinstance(leaf, nodes.PullBack)
            and isinstance(leaf.map, nodes.CellMap)
            and isinstance(leaf.map.parent, nodes.AbstractTopology)
            and leaf.map.reference_cell == cell
        ):
            slot, leaf = leaf.map.cell_slot, leaf.expression
        if leaf in fields and node.domain == cell:
            yield node, leaf, slot, order
        elif any(occurs(f, node) for f in fields):
            raise ValueError(
                "form argument must be evaluated at the reference sampling point", node
            )


def _basis_value(operand, q, axis, space, slot, offset, width, order, dim):
    element = space.element(slot)
    shape = (*space.value_shape, *(dim,) * order)
    partials = derivative_rows(dim, order)

    def column(dof, block=None):
        values = [
            operand[row, q, dof, c if block is None else 0]
            if block is None or block == c
            else nodes.Zero((), (), (), operand.scalar_type)
            for c in range(prod(space.value_shape))
            for row in partials
        ]
        for extent in reversed(shape):
            groups = (values[i : i + extent] for i in range(0, len(values), extent))
            values = [
                nodes.Zero((extent, *group[0].value_shape), (), (), operand.scalar_type)
                if all(isinstance(entry, nodes.Zero) for entry in group)
                else tensor(tuple(group))
                for group in groups
            ]
        return values[0]

    if width == element.dim and not space.block_shape:
        return column(axis)
    # Product members and cell slots occupy contiguous ranges. A blocked
    # element interleaves its components within each native basis column.
    values = [nodes.Zero(shape, (), (), operand.scalar_type)] * width
    for local, packed in enumerate(space.cell_dofs[slot]):
        dof, block = divmod(local, space.block_size)
        values[offset + packed] = column(dof, block if space.block_shape else None)
    return tensor(tuple(values))[axis]


def _argument_dof_layout(arguments, axes):
    """Assign each reference field a DOF axis and offset, and record each axis width."""
    fields = {}
    widths = {}
    for axis, entry in zip(axes, arguments, strict=True):
        offset = 0
        for member in argument_leaves(entry):
            f = member.operand if isinstance(member, nodes.Conjugate) else member
            space = f.space.space if isinstance(f.space, nodes.ConjugateSpace) else f.space
            if isinstance(space, nodes.MappedSpace):
                f = nodes.ReferenceValue(f, space)
                space = space.reference_space
            if not isinstance(space, BasixSpace):
                raise TypeError("evaluate_integrand requires Basix form arguments")
            fields[f] = (space, axis, offset)
            offset += space.num_dofs
        widths[axis] = offset
    return fields, widths


def _declare_basis_tables(orders, complex_elements, points, dimension):
    """Declare one runtime array per element at its highest requested derivative order."""
    tables = {}
    for data, order in orders.items():
        element = data.native
        shape = (
            comb(dimension + order, order),
            points.value_shape[0],
            element.dim,
            element.value_size,
        )
        label = f"basis_{data.digest:032x}_{points.digest:032x}_{order}"
        dtype = element.dtype
        if data in complex_elements:
            dtype = np.complex64 if dtype == np.float32 else np.complex128
        tables[element, order] = runtime_array(label, shape, dtype=dtype)
    return tables


def _tabulate_arguments(integral, arguments, points, q):
    body = integral.expression
    cell = integral.integration_domain
    axes = derived_indices("uflx_basix.form_dof", (integral, arguments, points, q), len(arguments))
    fields, widths = _argument_dof_layout(arguments, axes)
    uses = {}
    replacements = {}
    orders = {}
    complex_elements = set()
    for node, f, slot, order in _argument_uses(body, fields, cell):
        if 0 in node.value_shape:
            replacements[node] = nodes.Zero(node.value_shape, (), (), node.scalar_type)
            continue
        uses[node] = (f, slot, order)
        data = fields[f][0].element_data[slot]
        if node.scalar_type == ScalarType.complex:
            complex_elements.add(data)
        orders[data] = max(orders.get(data, 0), order)
    tables = _declare_basis_tables(orders, complex_elements, points, cell.dimension)
    for node, (f, slot, order) in uses.items():
        space, axis, offset = fields[f]
        data = space.element_data[slot]
        operand = tables[data.native, orders[data]]
        value = _basis_value(
            operand, q, axis, space, slot, offset, widths[axis], order, cell.dimension
        )
        if node.scalar_type == ScalarType.real and data in complex_elements:
            value = real_part(value)
        replacements[node] = value
    result = substitute_values(body, replacements)
    # Even an unused form slot contributes its local tensor axis.
    result = complete_family(tuple((dict(result.free_indices) | widths).items()), result)
    components = derived_indices(
        "uflx_basix.form_component", (integral, arguments, points, q), len(body.value_shape)
    )
    return component_tensor(indexed(result, components), axes + components), tables


def evaluate_integrand(form, points, q):
    """Evaluate the integrand of one lowered reference-cell form, leaving q free.

    The integral supplies the integrand and cell. Each declared form argument
    contributes a leading local DOF axis, in declaration order.
    The second result maps (native element, highest derivative order) to the
    runtime_array used for its form arguments. Supply element.tabulate(order, points)
    in the declared array dtype. An element used by a complex argument takes complex
    tabulations of the corresponding precision. Form arguments must be evaluated at the
    integration point. Coefficients and geometry retain their sampling expressions.
    """
    if not isinstance(form, Form) or not isinstance(form.expression, Integral):
        raise TypeError("expected a Form over a single reference-cell Integral")
    if form.expression.argument_spaces:
        raise ValueError("declare the form arguments on the outer Form")
    points = _real_array(points)
    mapping = _point_map(form.expression.integration_domain, points, q)
    integrand, tables = _tabulate_arguments(form.expression, form.arguments, points, q)
    return Integral(pull_back(integrand, mapping), mapping.parameter_domain), tables
