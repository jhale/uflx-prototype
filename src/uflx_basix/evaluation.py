# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

"""Symbolic point and integrand evaluation on Basix reference cells."""

from collections import defaultdict
from dataclasses import dataclass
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


@dataclass(frozen=True, slots=True)
class _ArgumentLayout:
    space: BasixSpace
    axis: Index
    offset: int


@dataclass(frozen=True, slots=True)
class _ArgumentUse:
    expression: AbstractExpression
    layout: _ArgumentLayout
    slot: int
    order: int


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
        match leaf:
            case nodes.PullBack(field, nodes.CellMap(nodes.AbstractTopology(), cell_slot) as map_):
                if map_.reference_cell == cell:
                    leaf, slot = field, cell_slot
        if leaf in fields and node.domain == cell:
            yield _ArgumentUse(node, fields[leaf], slot, order)
        elif any(occurs(f, node) for f in fields):
            raise ValueError(
                "form argument must be evaluated at the reference sampling point", node
            )


def _basis_value(operand, q, use, width, dim):
    layout = use.layout
    space = layout.space
    value_shape = space.value_shape
    value_size = prod(value_shape)
    derivative_shape = (dim,) * use.order
    rows = derivative_rows(dim, use.order)
    scalar_type = operand.scalar_type

    def pack(shape, entries):
        if not shape:
            return next(entries)
        extent, inner_shape = shape[0], shape[1:]
        children = tuple(pack(inner_shape, entries) for _ in range(extent))
        if all(isinstance(child, nodes.Zero) for child in children):
            return nodes.Zero((extent, *children[0].value_shape), (), (), scalar_type)
        return tensor(children)

    def native_component(dof, component):
        partials = (operand[row, q, dof, component] for row in rows)
        return pack(derivative_shape, partials)

    def column(dof, block=None):
        if block is None:
            components = (native_component(dof, component) for component in range(value_size))
            return pack(value_shape, components)
        blocked_components = [nodes.Zero(derivative_shape, (), (), scalar_type)] * value_size
        blocked_components[block] = native_component(dof, 0)
        return pack(value_shape, iter(blocked_components))

    if width == operand.value_shape[2] and not space.block_shape:
        return column(layout.axis)
    # Product members and cell slots occupy contiguous ranges. A blocked
    # element interleaves its components within each native basis column.
    zero = nodes.Zero(use.expression.value_shape, (), (), scalar_type)
    values = [zero] * width
    for local, packed in enumerate(space.cell_dofs[use.slot]):
        dof, block = divmod(local, space.block_size)
        values[layout.offset + packed] = column(dof, block if space.block_shape else None)
    return tensor(tuple(values))[layout.axis]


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
            fields[f] = _ArgumentLayout(space, axis, offset)
            offset += space.num_dofs
        widths[axis] = offset
    return fields, widths


def _declare_basis_table(data, uses, points, dimension):
    order = max(use.order for use in uses)
    needs_complex = any(use.expression.scalar_type == ScalarType.complex for use in uses)
    element = data.native
    shape = (
        comb(dimension + order, order),
        points.value_shape[0],
        element.dim,
        element.value_size,
    )
    label = f"basis_{data.digest:032x}_{points.digest:032x}_{order}"
    dtype = element.dtype
    if needs_complex:
        dtype = np.complex64 if dtype == np.float32 else np.complex128
    return order, runtime_array(label, shape, dtype=dtype)


def _group_argument_uses(uses):
    uses_by_element = defaultdict(list)
    empty_values = {}
    for use in uses:
        expression = use.expression
        if 0 in expression.value_shape:
            empty_values[expression] = nodes.Zero(
                expression.value_shape, (), (), expression.scalar_type
            )
            continue
        element = use.layout.space.element_data[use.slot]
        uses_by_element[element].append(use)
    return uses_by_element, empty_values


def _argument_replacements(uses, widths, points, q, dimension):
    """Share one basis table per element at these reference points."""
    uses_by_element, replacements = _group_argument_uses(uses)
    tables = {}
    for data, element_uses in uses_by_element.items():
        order, operand = _declare_basis_table(data, element_uses, points, dimension)
        tables[data.native, order] = operand
        table_is_complex = operand.scalar_type == ScalarType.complex
        for use in element_uses:
            value = _basis_value(operand, q, use, widths[use.layout.axis], dimension)
            if table_is_complex and use.expression.scalar_type == ScalarType.real:
                value = real_part(value)
            replacements[use.expression] = value
    return replacements, tables


def _tabulate_arguments(integral, arguments, points, q):
    body = integral.expression
    cell = integral.integration_domain
    sampling = (integral, arguments, points, q)
    axes = derived_indices("uflx_basix.form_dof", sampling, len(arguments))
    fields, widths = _argument_dof_layout(arguments, axes)

    uses = _argument_uses(body, fields, cell)
    replacements, tables = _argument_replacements(uses, widths, points, q, cell.dimension)
    result = substitute_values(body, replacements)

    # Even an unused form slot contributes its local tensor axis.
    free_indices = dict(result.free_indices) | widths
    result = complete_family(tuple(free_indices.items()), result)
    components = derived_indices("uflx_basix.form_component", sampling, len(body.value_shape))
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
    integral = form.expression
    if integral.argument_spaces:
        raise ValueError("declare the form arguments on the outer Form")
    points = _real_array(points)
    mapping = _point_map(integral.integration_domain, points, q)
    integrand, tables = _tabulate_arguments(integral, form.arguments, points, q)
    return Integral(pull_back(integrand, mapping), mapping.parameter_domain), tables
