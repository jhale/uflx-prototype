# SPDX-License-Identifier: MIT
"""Discretise a real UFLx form by expanding its fields in a reference basis.

Use one DOF axis per spatial factor. Mixed arguments keep their slot tree
until tabulation, when each nonzero block becomes a tensor expression.
"""

from collections.abc import Callable, Iterator, Mapping
from functools import cache, reduce
from itertools import product
from operator import mul
from typing import NamedTuple, cast

import basix
import numpy as np
from basix.finite_element import FiniteElement
from numpy import asarray, ones
from numpy.typing import NDArray

from uflx import algorithms, calculus, geometry, nodes, passes, tensors, types
from uflx._src.extension import (
    argument_leaves,
    derived_index,
    derived_indices,
    entry_function,
    map_argument,
    map_values,
)
from uflx._src.passes.contracts import in_core_normal_form
from uflx.binding import open_scope, substitute_values
from uflx.forms import form, function
from uflx.geometry import euclidean_space
from uflx.optimisation import lower_optimised, optimise, reduce_tensors
from uflx.tensors import index_sum
from uflx_basix.basis import BasixBasis
from uflx_basix.spaces import BasixSpace, function_space
from uflx_extensions import literals, quadrature

from .cells import BasixCell
from .evaluation import _native_value, _reference_tensor
from .tabulation import _projection_axis, basis_table_requests, tabulate_grid


def _fixed(n: types.Extent) -> int:
    if not isinstance(n, int):
        raise ValueError("Expected fixed finite element dimensions")
    return n


def _factors(
    field: nodes.Function, factorise: bool
) -> tuple[tuple[BasixSpace, ...], types.ValueSpace]:
    """Reference basis in the field's own DOF order."""
    mapped = field.mapped_space
    space = field.space if mapped is None else mapped.reference_space
    if field.scalar_type != "real":
        raise ValueError("Expected a real field")
    if isinstance(space, nodes.TensorProductSpace):
        if not all(isinstance(s, BasixSpace) for s in space.factors):
            raise ValueError("Expected Basix factors")
        factors = cast(tuple[BasixSpace, ...], space.factors)
        if any(s.value_shape for s in factors[:-1]):
            raise ValueError("Expected scalar leading factors")
        return factors, factors[-1].block_space
    if not isinstance(space, BasixSpace) or len(space.element_data) != 1:
        raise ValueError("Expected a real Basix field on one cell type")
    element = space.element_data[0].native
    if factorise and element.has_tensor_product_factorisation:
        (elements,) = element.get_tensor_product_representation()
        domain = space.domain
        cell = domain.cell_types[0] if isinstance(domain, nodes.AbstractTopology) else domain
        if not isinstance(cell, BasixCell):
            raise ValueError("Expected a Basix cell")
        factors = tuple(function_space(c, e) for c, e in zip(cell.factors, elements, strict=True))
        return factors, space.block_space
    return (space,), space.block_space


def _shape(field: nodes.Function, factorise: bool) -> tuple[int, ...]:
    factors, block = _factors(field, factorise)
    if not isinstance(block, nodes.EuclideanSpace):
        raise ValueError("Expected an ordinary coefficient block")
    return (*(f.element_data[0].native.dim for f in factors), *block.value_shape)


def dofs(field: nodes.Function, *, factorise: bool = False) -> nodes.Function:
    """Return the array associated with a free finite element field."""
    return function(euclidean_space(_shape(field, factorise)), ("dofs", field))


def _gradient_base(node: nodes.AbstractExpression) -> nodes.AbstractExpression:
    while isinstance(node, nodes.Gradient) and node.domain == node.expression.domain:
        node = node.expression
    return node


def _product_components(
    shape: tuple[int, ...], rank: int, dimension: int
) -> Iterator[tuple[tuple[int, ...], tuple[int, ...]]]:
    """Pair each value component with its derivative order on each interval."""
    for entry in product(*map(range, shape)):
        # For example, d_x d_y d_x of p(x) q(y) is p''(x) q'(y).
        directions = entry[rank:]
        yield entry[:rank], tuple(directions.count(k) for k in range(dimension))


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
            entries.append(index_sum(coefficient * weight, (self.axis,)))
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
            entries.append(index_sum(coefficient(component) * reduce(mul, factors), self.axes))
        return _reference_tensor(shape, tuple(entries))


def discretise(
    a: nodes.Form,
    *,
    factorise: bool = False,
    coefficients: Mapping[nodes.Function, nodes.AbstractExpression] | None = None,
) -> nodes.Form:
    """Replace each argument leaf by its DOF array, preserving the slot tree.

    Keep reference integrals exact. Free Basix fields, including geometry,
    become Euclidean functions identified by dofs(field). Supply coefficients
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
        value = (
            nodes.ReferenceValue(field, mapped)
            if isinstance(mapped, nodes.AbstractFunctionSpace)
            else field
        )
        axes = derived_indices("local_dof", (data,), len(factors))
        if len(factors) == 1:
            basis = BasixBasis(factors[0], 0)
            phi = basis[axes]
            if len(basis.value_shape) == 1 and in_core_normal_form(data):
                dense[value] = _DenseBasis(data, axes[0], basis)
        else:
            # Topologies acquire coordinates only after selecting the reference cell.
            if isinstance(value.domain, nodes.AbstractTopology):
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
        replacements[value] = index_sum(data[axes] * phi, axes)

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
        and isinstance(n.map.source, nodes.AbstractCoordinateDomain)
        and n.map.source.dimension == 0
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
        return form(lower_optimised(substitute_values(reference, replacements)), slots)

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
                reduce_tensors(tensors.indexed(value, indices))
                for indices in product(*map(range, shape))
            ),
        )

    return form(lower_operand(reference), slots)


def _literal(e: nodes.AbstractExpression) -> NDArray[np.float64]:
    data = asarray(literals.literal_values(e), dtype=np.float64)
    if not bool(data.size) or not bool(np.isfinite(data).all()):
        raise ValueError("Expected nonempty quadrature arrays with finite entries")
    return data


_Element = FiniteElement[np.float32] | FiniteElement[np.float64]


def _tabulate(
    element: _Element, order: int, points: tuple[nodes.AbstractExpression, ...], axis: int | None
) -> NDArray[np.float64]:
    raw = tabulate_grid(element, order, tuple(map(_literal, points)), axis)
    for exact in (-1.0, 0.0, 1.0):
        raw[np.abs(raw - exact) <= 16 * np.finfo(raw.dtype).eps] = exact
    return raw


class BasisTables:
    """Share Basix tables between early field sampling and argument tabulation.

    Construct once per Cartesian quadrature sum, before replacing any fields.
    The highest requested derivative includes all lower orders.
    """

    def __init__(self, expression: nodes.IndexSum) -> None:
        self._orders: dict[_Element, int] = {}
        for request in basis_table_requests(expression):
            element = request.element
            self._orders[element] = max(request.order, self._orders.get(element, 0))
            if element.has_tensor_product_factorisation:
                (factors,) = element.get_tensor_product_representation()
                for factor in factors:
                    self._orders[factor] = max(request.order, self._orders.get(factor, 0))
        self._rows = cache(_tabulate)
        self._factors = cache(_factors)
        self._matrices: dict[
            tuple[_Element, nodes.AbstractExpression, int], literals.ArrayLiteral
        ] = {}

    def order(self, element: _Element, required: int) -> int:
        """Include all uses of the same element on this grid in one tabulation."""
        return max(required, self._orders.get(element, 0))

    def interval(
        self, element: _Element, points: nodes.AbstractExpression, order: int
    ) -> NDArray[np.float64]:
        """Return rows up to the requested order, sharing equal point sets across axes."""
        if element.cell_type != basix.CellType.interval or order < 0:
            raise ValueError("Expected an interval element and nonnegative derivative order")
        highest = self.order(element, order)
        values = self._rows(element, highest, (points,), None)[: order + 1]
        values.flags.writeable = False
        return values

    def _matrix(
        self, element: _Element, point: nodes.AbstractExpression, order: int
    ) -> literals.ArrayLiteral | None:
        """Leave constant axes for simplification of the explicit sum."""
        key = element, point, order
        if key not in self._matrices:
            if order >= element.degree:
                return None
            values = self.interval(element, point, order)[order, :, :, 0]
            if bool(np.equal(values, values[:1, :]).all()):
                return None
            self._matrices[key] = literals.array(values)
        return self._matrices[key]

    def product(
        self,
        node: nodes.AbstractExpression,
        inputs: Mapping[nodes.Function, nodes.Function],
        points: tuple[nodes.AbstractExpression, ...],
        evaluate: Callable[
            [nodes.Function, tuple[literals.ArrayLiteral, ...], tuple[int, ...]],
            nodes.AbstractExpression,
        ],
    ) -> nodes.AbstractExpression | None:
        """Evaluate a field or its reference gradients, one component at a time.

        The callback receives DOFs, one point-by-DOF matrix per axis and the
        selected component. Unsupported fields and constant axes return None
        so discretise can simplify the explicit sum.
        """
        base = _gradient_base(node)
        if (
            not isinstance(base, nodes.PullBack)
            or not isinstance(base.map, nodes.CellMap)
            or base.map.cell_slot != 0
        ):
            return None
        value = base.expression
        field = value.expression if isinstance(value, nodes.ReferenceValue) else value
        if not isinstance(field, nodes.Function) or field not in inputs:
            return None
        if field.mapped_space != (value.space if isinstance(value, nodes.ReferenceValue) else None):
            return None
        factors, _ = self._factors(field, True)
        elements = tuple(f.element_data[0].native for f in factors)
        if len(elements) != len(points) or any(
            e.cell_type != basix.CellType.interval or bool(e.value_shape) for e in elements
        ):
            return None
        shape = tuple(map(_fixed, node.value_shape))
        rank = len(base.value_shape)
        entries = []
        for component, orders in _product_components(shape, rank, len(points)):
            matrices = []
            for element, point, order in zip(elements, points, orders, strict=True):
                matrix = self._matrix(element, point, order)
                if matrix is None:
                    return None
                matrices.append(matrix)
            entries.append(evaluate(inputs[field], tuple(matrices), component))
        return _reference_tensor(shape, tuple(entries))


def _selection(
    x: nodes.AbstractExpression,
) -> tuple[nodes.AbstractExpression, tuple[types.IndexEntry, ...]]:
    """Recover a bank of literal arrays and the indices selecting its leading axes."""
    if isinstance(x, nodes.ComponentTensor) and isinstance(x.opened.body, nodes.Indexed):
        entry = x.opened.body
        rank = len(x.value_shape)
        if rank > 0 and entry.indices[-rank:] == x.opened.axes:
            return entry.expression, entry.indices[:-rank]
    return x, ()


def _map_points(
    chart: nodes.DomainMap, points: nodes.AbstractExpression
) -> nodes.AbstractExpression:
    """Map all reference points, retaining the chart's entity and orientation selectors."""
    X = _literal(points)
    x = reduce_tensors(chart.parameterisation)
    tangents = []
    while isinstance(x, nodes.Sum):
        match x.second:
            case nodes.Product(tangent, nodes.Indexed(nodes.Coordinate(domain), (int(j),))) if (
                domain == chart.source
            ):
                tangents.append((j, tangent))
            case _:
                raise ValueError("Expected an affine subentity inclusion")
        x = x.first
    base, selectors = _selection(x)
    origin = _literal(base)
    mapped = np.broadcast_to(origin[..., None, :], (*origin.shape[:-1], len(X), origin.shape[-1]))
    for j, tangent in reversed(tangents):
        direction, indices = _selection(tangent)
        if indices != selectors:
            raise ValueError("Expected a common selection for the reference chart")
        mapped = mapped + X[:, j, None] * _literal(direction)[..., None, :]
    bank = literals.array(mapped)
    return bank[selectors] if bool(selectors) else bank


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
        inner,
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
    tables: dict[nodes.Function, NDArray[np.float64]] = {}
    map_points = cache(_map_points)
    # A Cartesian grid sampled before discretisation already knows the orders
    # needed by fields and arguments. Scan the discrete expression otherwise.
    orders: dict[tuple[nodes.AbstractExpression, _Element], int] = {}
    if basis_tables is None:
        requests = basis_table_requests(expression, map_points=map_points)
        orders = {(r.point_source, r.element): r.order for r in requests}

    def bind(data: NDArray[np.float64], name: str) -> nodes.AbstractExpression:
        t = function(euclidean_space(data.shape), name)
        tables[t] = data
        return t

    @cache
    def rows(
        element: FiniteElement[np.float32] | FiniteElement[np.float64],
        order: int,
        points: tuple[nodes.AbstractExpression, ...],
        axis: int | None,
        selector_count: int,
    ) -> nodes.AbstractExpression:
        # Share the full tabulation across selectors, sides and quadrature indices.
        if basis_tables is not None and axis is not None and len(points) > 1:
            raw = basis_tables.interval(element, points[axis], order)
        else:
            raw = _tabulate(element, order, points, axis)
        # Basix puts derivative order first. Move selector axes ahead of it.
        return bind(np.moveaxis(raw, 0, selector_count), f"basis{len(tables)}")

    @cache
    def sampler(
        mapping: nodes.DomainMap,
    ) -> Callable[[BasixBasis, int, int | None], nodes.AbstractExpression]:
        grid = quadrature.sampled_grid(mapping)
        if grid is None:
            raise NotImplementedError("Expected a fixed point table or Cartesian grid")
        if not isinstance(mapping.target, nodes.AbstractReferenceCell):
            raise ValueError("Expected a reference grid")
        dim = mapping.target.dimension
        qs, points, source = grid
        selectors: tuple[types.IndexEntry, ...] = ()
        if len(points) == 1:
            dense, selectors = _selection(points[0])
            points = (dense,)

        @cache
        def sample(phi: BasixBasis, order: int, axis: int | None) -> nodes.AbstractExpression:
            i = derived_index("basis_dof", phi)
            element = phi.element
            axes = qs
            if axis is not None and len(qs) > 1:
                axes = (qs[axis],)
                # Equal point sets share storage, but keep distinct free indices.
                axis = points.index(points[axis])
            highest = (
                orders[source, element]
                if basis_tables is None
                else basis_tables.order(element, order)
            )
            table = rows(element, highest, points, axis, len(selectors))
            if bool(selectors):
                table = table[selectors]
            dimension = dim if axis is None else 1
            value = _native_value(table, axes, i, element.value_shape, dimension, order)
            axes = derived_indices("basis_value", (value,), len(value.value_shape))
            return tensors.component_tensor(tensors.indexed(value, axes), (i, *axes))

        return sample

    grids: set[nodes.DomainMap] = set()
    summand, indices = expression.opened
    point_axes = set(indices)

    @cache
    def read(
        e: nodes.AbstractExpression, mapping: nodes.DomainMap | None = None
    ) -> nodes.AbstractExpression:
        match e:
            case nodes.Conjugate(x) | nodes.RealPart(x) if x.scalar_type == "real":
                return read(x, mapping)
            case nodes.PullBack(body, nodes.DomainMap(source, x, target)) if (
                isinstance(source, nodes.AbstractReferenceCell)
                and target == source.factors
                and x == calculus.coordinate(source)
            ):
                return read(body, mapping)
            case nodes.Integral(body, nodes.AbstractCoordinateDomain(dimension=0)):
                return read(body, mapping)
            case nodes.PullBack(
                body, nodes.DomainMap(nodes.AbstractCoordinateDomain(dimension=0)) as point
            ):
                # Nested interpolation can use a separate set of points.
                if mapping is None:
                    if set(dict(point.free_indices)) != point_axes:
                        raise ValueError("Sum indices must match the sampling grid")
                    grids.add(point)
                return read(body, point)
            case nodes.Function() | literals.ArrayLiteral():
                return e
            case _:
                pass
        if (
            mapping is None
            and isinstance(e, (nodes.Tensor, nodes.Zero))
            and bool(e.value_shape)
            and not bool(e.free_indices)
            and e.domain is None
            and not any(isinstance(n, nodes.Function) for n in algorithms.walk(e))
        ):
            return bind(_literal(e), "weights" if not bool(tables) else f"weights{len(tables)}")
        if e.is_pointwise:
            return map_values(e, lambda child: read(child, mapping))
        if isinstance(e, (nodes.Boolean, nodes.Integer, nodes.Float, nodes.Zero)):
            return e
        axis = None
        if isinstance(e, nodes.PullBack) and isinstance(e.map, nodes.DomainMap):
            axis = _projection_axis(e.map)
            if axis is None:
                if mapping is None or mapping.target != e.map.source:
                    raise ValueError("Expected a sampled reference inclusion")
                grid = quadrature.sampled_points(mapping)
                if grid is None:
                    raise NotImplementedError("Expected a dense grid on the reference inclusion")
                points, q, _ = grid
                parent = geometry.domain_map(
                    mapping.source, map_points(e.map, points)[q], e.map.target
                )
                grids.add(parent)
                return read(e.expression, parent)
            e = e.expression
        order = 0
        while isinstance(e, nodes.Gradient):
            order += 1
            e = e.expression
        if isinstance(e, nodes.PullBack) and isinstance(e.map, nodes.CellMap):
            e = e.expression
        if not isinstance(e, BasixBasis) or mapping is None:
            raise ValueError(f"Expected a sampled reference basis, got {type(e).__name__}")
        return sampler(mapping)(e, order, axis)

    slots = [tuple(entry_function(x) for x in argument_leaves(slot)) for slot in arguments]
    axes = {f: derived_indices("output", (f,), len(f.value_shape)) for f in a.bound()}
    results = {}
    sampled = read(summand)
    constants = {}
    for invariant in cellwise:
        for point in grids:
            if point.target == invariant.domain:
                x = optimise(read(invariant, point))
                if bool(x.free_indices):
                    constants[x] = substitute_values(x, {q: 0 for q, _ in x.free_indices})

    for block in product(*slots):
        replacements = {
            f: _columns(f, indices) if f in block else nodes.Zero(f.value_shape, (), (), "real")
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
        integrand = tensors.component_tensor(tensors.indexed(value, extra), (*outputs, *extra))
        results[block] = index_sum(integrand, indices)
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
        return nodes.Zero(shape, (), (), "real"), tables
    (expr,) = results.values()
    return expr, tables
