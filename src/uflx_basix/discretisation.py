# SPDX-License-Identifier: MIT
"""Discretise a real UFLx form by expanding its fields in a reference basis.

Use one DOF axis per spatial factor. Mixed arguments keep their slot tree
until tabulation, when each nonzero block becomes a tensor expression.
"""

from collections.abc import Mapping
from functools import cache, reduce
from itertools import product
from operator import mul
from typing import NamedTuple, cast

import basix
import numpy as np
from numpy import ones
from numpy.typing import NDArray

from uflx import algorithms, calculus, geometry, nodes, passes, tensors
from uflx._src.extension import (
    argument_leaves,
    derived_indices,
    entry_function,
    in_core_normal_form,
    is_point_domain,
    map_argument,
    map_values,
)
from uflx.arithmetic import zero
from uflx.binding import open_scope, substitute_values
from uflx.forms import form, function, value_space
from uflx.geometry import reference_value
from uflx.optimisation import lower_optimised, optimise, reduce_tensors
from uflx.tensors import index_sum
from uflx_extensions import literals

from ._sampling import BasisTables as BasisTables
from ._sampling import sample_sum
from .basis import BasixBasis, _factors, _fixed, _gradient_base, _product_components
from .cells import BasixCell
from .evaluation import _reference_tensor


def _shape(field: nodes.Function, factorise: bool) -> tuple[int, ...]:
    factors, shape = _factors(field, factorise)
    return (*(f.elements[0].dim for f in factors), *shape)


def dofs(field: nodes.Function, *, factorise: bool = False) -> nodes.Function:
    """Return the array associated with a free finite element field."""
    return function(value_space(_shape(field, factorise)), ("dofs", field))


class _DenseBasis(NamedTuple):
    """A scalar cell basis shared by all components of a DOF array."""

    data: nodes.AbstractExpression
    axis: nodes.Index
    basis: BasixBasis

    def evaluate(self, cell: nodes.CellMap, shape: tuple[int, ...]) -> nodes.AbstractExpression:
        """Only the basis depends on the reference point, including for the Jacobian."""
        rank = len(self.data.value_shape) - 1
        column: nodes.AbstractExpression = geometry.pull_back(self.basis, cell)
        for _ in shape[rank:]:
            column = calculus.gradient(column, cell.source)
        entries = []
        for entry in product(*map(range, shape)):
            coefficient = reduce_tensors(self.data[self.axis, *entry[:rank]])
            weight = column[self.axis, *entry[rank:]]
            entries.append(index_sum(coefficient * weight, self.axis))
        return _reference_tensor(shape, tuple(entries))


class _ProductBasis(NamedTuple):
    """A DOF array contracted against one scalar basis per interval."""

    data: nodes.AbstractExpression
    axes: tuple[nodes.Index, ...]
    columns: tuple[nodes.PullBack, ...]

    def derivative(self, shape: tuple[int, ...], rank: int) -> nodes.AbstractExpression:
        """Differentiate only the factors selected by the trailing gradient axes."""

        @cache
        def column(k: int, order: int) -> nodes.AbstractExpression:
            projected = self.columns[k]
            assert isinstance(projected.expression, BasixBasis)
            axis = projected.expression.space.domain
            assert isinstance(axis, BasixCell)
            basis: nodes.AbstractExpression = projected.expression
            for _ in range(order):
                basis = calculus.gradient(basis, axis)
            return geometry.pull_back(basis, projected.map)[self.axes[k], *((0,) * order)]

        @cache
        def coefficient(component: tuple[int, ...]) -> nodes.AbstractExpression:
            return reduce_tensors(self.data[(*self.axes, *component)])

        entries = []
        for component, orders in _product_components(shape, rank, len(self.axes)):
            factors = (column(k, order) for k, order in enumerate(orders))
            entries.append(index_sum(coefficient(component) * reduce(mul, factors), *self.axes))
        return _reference_tensor(shape, tuple(entries))


def discretise(
    a: nodes.Form,
    *,
    factorise: bool = False,
    coefficients: Mapping[nodes.Function, nodes.AbstractExpression] | None = None,
) -> nodes.Form:
    """Replace each argument leaf by its DOF array, preserving the slot tree.

    Keep reference integrals exact. Free Basix fields, including geometry,
    become tensor-valued functions identified by dofs(field). Supply coefficients
    to override individual arrays. Domain-independent parameters stay free.
    With factorise=True, expose the DOF axes of native tensor products.
    Already sampled forms retain their point maps and reduction axes.
    """
    replacements: dict[nodes.AbstractExpression, nodes.AbstractExpression] = {}
    dense: dict[nodes.AbstractExpression, _DenseBasis] = {}
    products: dict[nodes.AbstractExpression, _ProductBasis] = {}

    def expand(field: nodes.Function, data: nodes.AbstractExpression) -> None:
        factors, _ = _factors(field, factorise)
        # Reference lowering exposes the pre-Piola value of a mapped field.
        mapped = field.mapped_space
        value = reference_value(field, mapped) if isinstance(mapped, nodes.AbstractSpace) else field
        axes = derived_indices("local_dof", (data,), len(factors))
        if len(factors) == 1:
            basis = BasixBasis(factors[0], 0)
            phi = basis[axes]
            if len(basis.value_shape) == 1 and in_core_normal_form(data):
                dense[value] = _DenseBasis(data, axes[0], basis)
        else:
            # Topologies acquire coordinates only after selecting the reference cell.
            if isinstance(value.domain, nodes.AbstractTopology) and not isinstance(
                value.domain, nodes.AbstractReferenceCell
            ):
                value = geometry.pull_back(value, value.domain[0])
            if isinstance(value.domain, nodes.AbstractReferenceCell):
                domain = value.domain
            elif isinstance(value.domain, tuple) and all(
                isinstance(d, BasixCell) for d in value.domain
            ):
                domain = cast(tuple[BasixCell, ...], value.domain)
            else:
                raise ValueError("Expected a reference cell or its spatial factors")
            x = calculus.coordinate(domain)
            projected = []
            for k, space in enumerate(factors):
                if (
                    not isinstance(space.domain, BasixCell)
                    or space.domain.cell_type != basix.CellType.interval
                ):
                    raise ValueError("Expected interval factors")
                projection = geometry.domain_map(domain, tensors.tensor((x[k],)), space.domain)
                projected.append(geometry.pull_back(BasixBasis(space, 0), projection))
            phi = reduce(mul, (c[i] for c, i in zip(projected, axes, strict=True)))
            if all(len(c.value_shape) == 1 for c in projected):
                products[value] = _ProductBasis(data, axes, tuple(projected))
        component = data[axes]
        replacements[value] = index_sum(component * phi, *axes)

    def argument(field: nodes.Function | nodes.Conjugate) -> nodes.Function:
        if not isinstance(field, nodes.Function):
            raise ValueError("Expected real function arguments")
        result = dofs(field, factorise=factorise)
        expand(field, result)
        return result

    # Coefficient data may itself refer to DOFs from the cached opening.
    body, arguments = open_scope(a)
    slots = tuple(map_argument(argument, entry) for entry in arguments)
    bound = {f for entry in arguments for f in argument_leaves(entry)}
    if coefficients is None:
        coefficients = {}
    for field, data in coefficients.items():
        if field in a.bound():
            raise ValueError("Use partial to supply a form argument")
        shape = _shape(field, factorise)
        if data.value_shape != shape or data.domain is not None:
            raise ValueError(f"Expected a coefficient array of shape {shape}")
        expand(field, data)

    sampled = isinstance(body, nodes.IndexSum) and any(
        isinstance(n, nodes.PullBack)
        and isinstance(n.map, nodes.DomainMap)
        and is_point_domain(n.map.source)
        for n in algorithms.walk(body)
    )
    reference = body if sampled else lower_optimised(body)
    for node in algorithms.walk(reference):
        if (
            isinstance(node, nodes.Function)
            and node not in coefficients
            and node not in bound
            and node.domain is not None
        ):
            expand(node, dofs(node, factorise=factorise))

    if isinstance(reference, nodes.Integral):
        return form(lower_optimised(substitute_values(reference, replacements)), *slots)

    # Keep the original point maps and reduction axes. Lower only the
    # reference operands inserted at those points.
    @cache
    def lower_operand(node: nodes.AbstractExpression) -> nodes.AbstractExpression:
        if (
            node.is_pointwise
            or isinstance(node, nodes.Integral)
            or (isinstance(node, nodes.PullBack) and isinstance(node.map, nodes.DomainMap))
        ):
            return map_values(node, lower_operand)
        if node.domain is None:
            return node
        shape = tuple(map(_fixed, node.value_shape))
        base = _gradient_base(node)
        if isinstance(base, nodes.PullBack) and isinstance(base.map, nodes.CellMap):
            if base.expression in dense:
                return dense[base.expression].evaluate(base.map, shape)
        if base is not node and base in products:
            basis = products[base]
            if shape[-1] == len(basis.axes):
                return basis.derivative(shape, len(base.value_shape))
        value = lower_optimised(substitute_values(node, replacements))
        if not bool(shape):
            return value
        return _reference_tensor(
            shape,
            tuple(
                reduce_tensors(tensors.indexed(value, *indices))
                for indices in product(*map(range, shape))
            ),
        )

    return form(lower_operand(reference), *slots)


def _columns(arg: nodes.Function, axes: tuple[nodes.Index, ...]) -> nodes.AbstractExpression:
    """Apply one canonical basis per axis without a flattened product identity."""
    inner = derived_indices("column", (arg,), len(axes))
    return tensors.component_tensor(
        reduce(
            mul,
            (
                tensors.identity(_fixed(n))[i, j]
                for n, i, j in zip(arg.value_shape, axes, inner, strict=True)
            ),
        ),
        *inner,
    )


def tabulate_blocks(
    a: nodes.Form,
    *,
    cellwise: tuple[nodes.AbstractExpression, ...] = (),
    basis_tables: BasisTables | None = None,
) -> tuple[
    dict[tuple[nodes.Function, ...], nodes.AbstractExpression],
    dict[nodes.Function, NDArray[np.float64]],
]:
    """Sample a discrete sum and expose one tensor per nonzero combination of slots.

    For a subentity inclusion and dense rule, sample the parent basis
    and its reference derivatives at the mapped points. The lowered form
    already contains the change of measure.

    Block keys use the DOF functions from ``a.opened.arguments``, in slot order.
    The second result maps free table functions to basis and weight arrays. In the native
    Basix layout, snap basis entries within 16 double-precision epsilons
    of zero or signed unity to those values. Expressions in
    cellwise must be constant across the cell. Evaluate each at the first
    point when it occurs in the simplified block. Pass basis_tables to reuse
    interval rows already sampled for free fields on this grid.
    """
    body, arguments = a.opened
    expression = passes.expand_applications(body)
    if not isinstance(expression, nodes.IndexSum):
        raise ValueError("Expected one sampled quadrature sum")
    sampled, constants, tables = sample_sum(expression, cellwise, basis_tables)
    summand, indices = expression.opened
    slots = [tuple(entry_function(x) for x in argument_leaves(slot)) for slot in arguments]
    axes = {f: derived_indices("output", (f,), len(f.value_shape)) for f in a.bound()}
    results = {}
    for block in product(*slots):
        replacements = {
            f: _columns(f, indices) if f in block else zero(f.value_shape, (), (), "real")
            for f, indices in axes.items()
        }
        selected = substitute_values(sampled, replacements)
        value = optimise(selected)
        if bool(constants):
            value = substitute_values(value, constants)
        if isinstance(value, nodes.Zero):
            continue
        # A cellwise substitution can remove the last use of a quadrature axis.
        for q, size in summand.free_indices:
            if q not in dict(value.free_indices):
                value = literals.array(ones(_fixed(size)))[q] * value
        outputs = tuple(i for f in block for i in axes[f])
        extra = derived_indices("result", (expression,), len(value.value_shape))
        integrand = tensors.component_tensor(tensors.indexed(value, *extra), *outputs, *extra)
        results[block] = index_sum(integrand, *indices)
    return results, tables


def tabulate(
    a: nodes.Form,
) -> tuple[nodes.AbstractExpression, dict[nodes.Function, NDArray[np.float64]]]:
    """Expose the DOF axes of a sampled form as a dense tensor."""
    if any(isinstance(slot, tuple) for slot in a.opened.arguments):
        raise ValueError("Select a dense argument block before tabulation")
    results, tables = tabulate_blocks(a)
    if not bool(results):
        shape = tuple(n for f in a.bound() for n in f.value_shape) + a.value_shape
        return zero(shape, (), (), "real"), tables
    (expr,) = results.values()
    return expr, tables
