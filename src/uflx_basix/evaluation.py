# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

"""Symbolic integrand evaluation with Basix tabulation tables."""

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from math import comb, prod

import numpy as np
from numpy.typing import ArrayLike

from uflx import nodes, types
from uflx._src.extension import (
    argument_leaves,
    complete_family,
    derived_index,
    derived_indices,
    entry_function,
    expression_operands,
    promote,
)
from uflx.arithmetic import num, real_part, zero
from uflx.binding import occurs, substitute_values
from uflx.calculus import integral as make_integral
from uflx.geometry import pull_back, reference_value
from uflx.tensors import component_tensor, index_sum, indexed, tensor, value_basis
from uflx_extensions.literals import as_real_array
from uflx_extensions.quadrature import _point_map, evaluate_at_points
from uflx_extensions.runtime_arrays import runtime_array

from ._layout import (
    check_coefficient_shape,
    coefficient_shape,
    component_indices,
    factor_leaves,
    take_entries,
)
from .basis import BasixBasis, derivative_rows
from .cells import BasixCell
from .spaces import BasixSpace, as_basix_space, element_and_value


@dataclass(frozen=True, slots=True)
class _ArgumentLayout:
    space: BasixSpace
    axis: nodes.Index
    offset: int
    block: nodes.Index | None
    value: nodes.ValueSpace | None


@dataclass(frozen=True, slots=True)
class _ArgumentUse:
    expression: nodes.AbstractExpression
    layout: _ArgumentLayout
    slot: int
    order: int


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
                if map_.source == cell:
                    leaf, slot = field, cell_slot

        if leaf in fields and node.domain == cell:
            yield _ArgumentUse(node, fields[leaf], slot, order)
        elif any(occurs(f, node) for f in fields):
            raise ValueError(
                "form argument must be evaluated at the reference sampling point", node
            )


def _reference_tensor(
    shape: Sequence[int], entries: tuple[nodes.AbstractExpression, ...]
) -> nodes.AbstractExpression:
    """Pack scalar entries in value-major order with derivative axes last."""
    if len(entries) != prod(shape):
        raise ValueError("Wrong number of reference tensor entries")
    values = iter(entries)

    def pack(axis: int) -> nodes.AbstractExpression:
        if axis == len(shape):
            return next(values)
        return tensor(tuple(pack(axis + 1) for _ in range(shape[axis])))

    return pack(0)


def _native_value(
    operand: nodes.AbstractExpression,
    points: tuple[nodes.Index, ...],
    dof: nodes.Index | int,
    value_shape: Sequence[int],
    dim: int,
    order: int,
) -> nodes.AbstractExpression:
    rows = derivative_rows(dim, order)
    entries = tuple(
        operand[row, *points, dof, component]
        for component in range(prod(value_shape))
        for row in rows
    )
    return _reference_tensor((*value_shape, *((dim,) * order)), entries)


def _basis_value(operand, q, use, width, dim):
    layout = use.layout
    space = layout.space
    value_shape = layout.value.value_shape if layout.value else space.value_shape
    scalar_type = operand.scalar_type

    def column(dof, block=None):
        value = _native_value(
            operand, (q,), dof, value_shape if block is None else (), dim, use.order
        )
        if block is None:
            return value
        # A product basis function is the scalar basis times a value-space basis tensor.
        basis = value_basis(layout.value)
        rank = len(value_shape)
        axes = derived_indices("uflx_basix.block_basis", (basis, block, value), rank + use.order)
        return component_tensor(basis[block, *axes[:rank]] * indexed(value, *axes[rank:]), *axes)

    if layout.block is not None:
        return column(layout.axis, layout.block)
    if width == operand.value_shape[2] and layout.value is None:
        return column(layout.axis)

    # Product members and cell slots occupy contiguous ranges.
    empty = zero(use.expression.value_shape, (), (), scalar_type)
    values = [empty] * width
    size = prod(value_shape) if layout.value else 1
    for dof, packed in enumerate(space.cell_dofs[use.slot]):
        for k in range(size):
            values[layout.offset + packed * size + k] = column(dof, k if layout.value else None)

    return tensor(tuple(values))[layout.axis]


def _argument_dof_layout(arguments, axes):
    """Assign each reference field a DOF axis and offset, and record each axis width."""
    fields = {}
    widths = {}

    for axis, entry in zip(axes, arguments, strict=True):
        widths[axis] = 0
        members = tuple(argument_leaves(entry))
        for member in members:
            f = entry_function(member)
            space, value = element_and_value(f.space)
            if space is None:
                raise TypeError("evaluate_integrand requires Basix form arguments")
            if f.mapped_space is not None:
                f = reference_value(f, f.mapped_space)

            # A scalar element times a value space has a Cartesian DOF layout. A sum of
            # fields or cell slots instead occupies contiguous packed ranges.
            offset = widths[axis]
            block = None
            size = prod(value.value_shape) if value else 1
            if value and len(members) == len(space.element_data) == 1:
                block = derived_index("uflx_basix.form_block", axis)
                widths[axis] = space.elements[0].dim
                widths[block] = size
            else:
                widths[axis] += space.num_dofs * size
            fields[f] = _ArgumentLayout(space, axis, offset, block, value)

    return fields, widths


def _declare_basis_table(data, uses, points, dimension):
    order = max(use.order for use in uses)
    needs_complex = any(use.expression.scalar_type == types.ScalarType.complex for use in uses)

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
            empty_values[expression] = zero(expression.value_shape, (), (), expression.scalar_type)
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
        table_is_complex = operand.scalar_type == types.ScalarType.complex

        for use in element_uses:
            value = _basis_value(operand, q, use, widths[use.layout.axis], dimension)
            if table_is_complex and use.expression.scalar_type == types.ScalarType.real:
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
    return component_tensor(indexed(result, *components), *tuple(widths), *components), tables


def evaluate_integrand(form: nodes.Form, points, q: nodes.Index):
    """Evaluate the integrand of one lowered reference-cell form, leaving q free.

    The leading axes hold the local DOFs of each argument in declaration order.
    A scalar element times a value space contributes two axes, native DOF followed by
    independent component. Flatten these together for interleaved numbering.
    All other arguments, including mixed fields and multiple cell slots,
    contribute one packed DOF axis each.
    The second result maps (native element, highest derivative order) to the
    runtime_array used for its form arguments. Supply element.tabulate(order, points)
    in the declared array dtype. An element used by a complex argument takes complex
    tabulations of the corresponding precision. Form arguments must be evaluated at the
    integration point. Coefficients and geometry retain their sampling expressions.
    """
    if not isinstance(form, nodes.Form) or not isinstance(form.opened.body, nodes.Integral):
        raise TypeError("expected a Form over a single reference-cell Integral")
    integral, arguments = form.opened
    if integral.argument_spaces:
        raise ValueError("declare the form arguments on the outer Form")
    cell = integral.integration_domain
    if not isinstance(cell, BasixCell):
        raise ValueError("integrand evaluation needs a Basix reference cell")

    points = as_real_array(points)
    mapping = _point_map(cell, points, q)
    integrand, tables = _tabulate_arguments(integral, arguments, points, q)
    return make_integral(pull_back(integrand, mapping), mapping.source), tables


def _cell_factor(space):
    if isinstance(space, nodes.ValueSpace):
        return space
    ref = as_basix_space(space)
    if ref is None:
        raise TypeError("expected a Basix field space or a value space")
    if not isinstance(ref.domain, nodes.AbstractReferenceCell):
        if len(ref.element_data) != 1:
            raise ValueError("select a reference-cell space for each multi-cell factor")
        return ref[0]
    return ref


def evaluate_reference_field(
    space: nodes.AbstractSpace,
    coefficients: nodes.AbstractExpression | ArrayLike,
    points: Sequence[nodes.AbstractExpression | ArrayLike],
) -> nodes.AbstractExpression:
    """Build the sum-factorised reference values on a Cartesian grid of point sets.

    Supply a tuple of point arrays, one per spatial factor in declaration order.
    Each array has shape (number of points, reference dimension) and may be a
    literal or symbolic input. The result has one axis per point set followed
    by the reference value axes. Mapped spaces supply their reference basis.
    Select a cell explicitly for a topology with multiple cell slots.

    Coefficients have one axis per leaf factor, with the last factor varying
    fastest. For scalar interval spaces U = P2, V = P3 and E = value_space((2,)),
    both tensor_product(U, V, E) and tensor_product(U, tensor_product(V, E))
    accept coefficients shaped (3, 4, 2) or a flat array of length 24,
    with entry ``(i * 4 + j) * 2 + k`` giving component ``k`` for DOFs ``i, j``.

    Each spatial factor contributes a separate sum. Value factors select components.
    basis_table_requests(result) identifies the per-factor native tabulations.
    """
    factors = tuple(map(_cell_factor, factor_leaves(space)))
    grids = tuple(as_real_array(grid) for grid in points)
    spatial = sum(isinstance(factor, BasixSpace) for factor in factors)
    if len(grids) != spatial:
        raise ValueError(f"expected {spatial} factor point sets, got {len(grids)}")
    shape = coefficient_shape(factors, as_basix_space)
    if not isinstance(coefficients, nodes.AbstractExpression):
        data = np.asarray(coefficients)
        check_coefficient_shape(data.shape, shape)
        data = data.reshape(shape)
        coefficients = as_real_array(data.real)
        if np.iscomplexobj(data):
            coefficients = coefficients + num(1j) * as_real_array(data.imag)
    if coefficients.domain is not None or coefficients.free_indices or coefficients.argument_spaces:
        raise ValueError("expected a domain-independent array of local coefficients")
    if coefficients.scalar_type not in (types.ScalarType.real, space.scalar_type):
        raise ValueError("coefficient scalar type is incompatible with the space")

    if coefficients.value_shape != shape:
        check_coefficient_shape(coefficients.value_shape, shape)
        coefficients = take_entries(coefficients, np.arange(prod(shape)).reshape(shape))

    coefficients = promote(space, coefficients)
    operands = (space, coefficients, grids)
    dofs = derived_indices("uflx_basix.field_dof", operands, len(factors))
    qs = derived_indices("uflx_basix.field_point", operands, spatial)
    samples = iter(zip(grids, qs, strict=True))
    components = []
    terms = []
    value = indexed(coefficients, *dofs)
    for pos, (factor, dof) in enumerate(zip(factors, dofs, strict=True)):
        axes = derived_indices(
            "uflx_basix.field_component", (*operands, pos), len(factor.value_shape)
        )
        if isinstance(factor, BasixSpace):
            grid, q = next(samples)
            basis = evaluate_at_points(BasixBasis(factor, 0), grid, q)
            terms.append((indexed(basis, dof, *axes), dof))
        elif len(axes) == 1:
            axes = (dof,)
        else:
            positions = component_indices(factor)
            packed = component_tensor(value, dof)
            value = indexed(take_entries(packed, positions), *axes)
        components.extend(axes)

    for entry, dof in reversed(terms):
        value = index_sum(entry * value, dof)
    return component_tensor(value, *qs, *components)
