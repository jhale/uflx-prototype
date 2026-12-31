# SPDX-License-Identifier: MIT
"""Sample reference bases on fixed grids and bind numerical arrays to a quadrature sum."""

from collections.abc import Callable, Mapping
from functools import cache
from itertools import product
from math import comb

import basix
import numpy as np
from basix.finite_element import FiniteElement
from numpy import asarray
from numpy.typing import NDArray

from uflx import algorithms, geometry, nodes, tensors, types
from uflx._src.extension import (
    derived_index,
    derived_indices,
    is_point_domain,
    map_values,
    pack_tensor,
)
from uflx.binding import open_scope, value_substitution
from uflx.forms import apply, dual_space, operator, tensor_product, transport, value_space, variable
from uflx.optimisation import lower_optimised, optimise, reduce_tensors
from uflx_extensions import literals, quadrature

from . import cells
from ._elements import element_data
from ._entities import entity_vertices, facet_points, selection
from .basis import _fixed, _gradient_base, _product_components, _space_factors
from .evaluation import _native_value
from .spaces import _basis_data, _descriptors
from .tabulation import (
    BasisTable,
    _product_cell,
    _projection_axis,
    basis_table_requests,
    tabulate_grid,
)


def _literal(e: nodes.AbstractExpression) -> NDArray[np.float64]:
    data = asarray(literals.literal_values(e), dtype=np.float64)
    if not bool(data.size) or not bool(np.isfinite(data).all()):
        raise ValueError("Expected nonempty quadrature arrays with finite entries")

    return data


_Element = FiniteElement[np.float32] | FiniteElement[np.float64]
TableSource = BasisTable | nodes.AbstractExpression
_Bind = Callable[[NDArray[np.float64], str], nodes.Variable]


def _tabulate(
    element: _Element, order: int, points: tuple[nodes.AbstractExpression, ...], axis: int | None
) -> NDArray[np.float64]:
    return _snap(tabulate_grid(element, order, tuple(map(_literal, points)), axis))


def _snap(raw: NDArray[np.float64]) -> NDArray[np.float64]:
    """Round near-zero and near-unit entries of a fresh Basix table."""
    for exact in (-1.0, 0.0, 1.0):
        raw[np.abs(raw - exact) <= 16 * np.finfo(raw.dtype).eps] = exact

    return raw


ProductEvaluation = Callable[
    [nodes.Variable, tuple[literals.ArrayLiteral, ...], tuple[int, ...]], nodes.AbstractExpression
]


_Factor = Callable[[_Element, nodes.AbstractExpression, int], NDArray[np.float64]]


def factor_tables(
    expression: nodes.IndexSum, bases: Mapping[nodes.Variable, _Element] | None = None
) -> _Factor:
    """Share the highest derivative table between all uses of a factor on one grid."""
    orders: dict[_Element, int] = {}
    for request in basis_table_requests(expression, bases=bases):
        for element in request.elements_with_factors():
            orders[element] = max(request.order, orders.get(element, 0))

    tabulate = cache(_tabulate)

    def factor(
        element: _Element, points: nodes.AbstractExpression, order: int
    ) -> NDArray[np.float64]:
        if order < 0:
            raise ValueError("Expected a nonnegative derivative order")

        highest = max(order, orders.get(element, 0))
        rows = comb(_fixed(points.value_shape[-1]) + order, order)
        values = tabulate(element, highest, (points,), None)[:rows]
        values.flags.writeable = False
        return values

    return factor


def _product(
    matrix: Callable[
        [_Element, nodes.AbstractExpression, tuple[int, ...]], literals.ArrayLiteral | None
    ],
    node: nodes.AbstractExpression,
    inputs: Mapping[nodes.Variable, nodes.AbstractExpression],
    points: tuple[nodes.AbstractExpression, ...],
    evaluate: ProductEvaluation,
) -> nodes.AbstractExpression | None:
    """Evaluate a field or its reference gradients, one component at a time.

    The callback receives DOFs, one point-by-DOF matrix per axis and the
    selected component. Unsupported fields and constant axes return None
    so discretise can expand the field as an explicit sum.
    """
    base = _gradient_base(node)

    # Coordinates already live on the reference cell after geometry lowering.
    if isinstance(base, nodes.Variable) and isinstance(base.domain, cells.BasixCell):
        value = base
    elif (
        isinstance(base, nodes.PullBack)
        and isinstance(base.map, nodes.Inclusion)
        and base.map.slot == 0
    ):
        value = base.expression
    else:
        return None

    match value:
        case nodes.ReferenceValue(expression=nodes.Variable() as f) if (
            value.coefficient_space is not None
        ):
            field = f
        case nodes.Variable() if transport(value.space) is None:
            field = value
        case _:
            return None

    data = inputs.get(field)
    if not isinstance(data, nodes.Variable):
        return None

    factors, _ = _space_factors(field.space, True)
    elements = tuple(_descriptors(f)[0].native for f in factors)

    if len(elements) != len(points) or any(bool(e.value_shape) for e in elements):
        return None

    shape = tuple(map(_fixed, node.value_shape))
    rank = len(base.value_shape)
    entries = []
    dimensions = tuple(_fixed(point.value_shape[-1]) for point in points)

    for component, derivatives in _product_components(shape, rank, dimensions):
        matrices = []
        for element, point, directions in zip(elements, points, derivatives, strict=True):
            data_matrix = matrix(element, point, directions)
            if data_matrix is None:
                return None

            matrices.append(data_matrix)

        entries.append(evaluate(data, tuple(matrices), component))

    return pack_tensor(shape, tuple(entries))


def sample_products(
    term: nodes.IndexSum,
    point: nodes.DomainMap,
    inputs: Mapping[nodes.Variable, nodes.AbstractExpression],
    transform: ProductEvaluation,
    factor: _Factor,
) -> nodes.IndexSum:
    """Represent separable field evaluations before expanding the argument bases."""
    grid = quadrature.sampled_grid(point)
    if grid is None or len(grid[0]) not in (2, 3):
        return term

    axes, points, _ = grid

    @cache
    def matrix(
        element: _Element, points: nodes.AbstractExpression, directions: tuple[int, ...]
    ) -> literals.ArrayLiteral | None:
        # Leave constant axes to simplification of the explicit sum.
        order = len(directions)
        if order >= element.degree:
            return None

        row = basix.index(*(directions.count(d) for d in range(_fixed(points.value_shape[-1]))))
        values = factor(element, points, order)[row, :, :, 0]
        if bool(np.equal(values, values[:1, :]).all()):
            return None

        return literals.array(values)

    @cache
    def read(e: nodes.AbstractExpression, inside: bool = False) -> nodes.AbstractExpression:
        match e:
            case nodes.PullBack(_, mapping) if mapping == point:
                return map_values(e, lambda child: read(child, True))
            case nodes.Division(nodes.Absolute(det), nodes.Determinant() as denominator) if (
                det == denominator
            ):
                # Match the discretised cell orientation before contracting fields.
                return e
            case _ if e.is_pointwise or isinstance(e, nodes.Integral):
                return map_values(e, lambda child: read(child, inside))
            case _ if inside and e.domain == point.target:
                value = _product(
                    matrix,
                    e,
                    inputs,
                    points,
                    lambda data, matrices, c: transform(data, matrices, c)[axes],
                )
                return value if value is not None else e
            case _:
                return e

    result = read(term)
    assert isinstance(result, nodes.IndexSum)
    return result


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
    inclusion: nodes.DomainMap, points: nodes.AbstractExpression
) -> nodes.AbstractExpression:
    """Map all reference points, retaining the map's entity and orientation selectors."""
    X = _literal(points)
    x = reduce_tensors(inclusion.expression)

    # Composition with a factor projection selects components of the affine map.
    components = None
    match x:
        case nodes.Tensor((nodes.Indexed(parent, (int(),)), *_)):
            if all(
                isinstance(e, nodes.Indexed)
                and e.expression == parent
                and len(e.indices) == 1
                and isinstance(e.indices[0], int)
                for e in x.entries
            ):
                components = [e.indices[0] for e in x.entries]
                x = parent

    tangents = []

    while isinstance(x, nodes.Sum):
        match x.second:
            case nodes.Product(tangent, nodes.Indexed(nodes.Coordinate(domain), (int(j),))) if (
                domain == inclusion.source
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
            raise ValueError("Expected a common selection for the reference map")

        mapped = mapped + X[:, j, None] * _literal(direction)[..., None, :]

    if components is not None:
        mapped = mapped[..., components]

    bank = literals.array(mapped)
    return bank[selectors] if bool(selectors) else bank


def _basis_value(
    phi: nodes.Variable,
    table: nodes.AbstractExpression,
    points: tuple[nodes.Index, ...],
    dimension: int,
    order: int,
) -> nodes.AbstractExpression:
    i = derived_index("basis_dof", phi)
    value = _native_value(table, points, i, phi.value_shape[1:], dimension, order)
    axes = derived_indices("basis_value", (value,), len(value.value_shape))
    return tensors.component_tensor(value[axes], i, *axes)


def facet_values(
    expression: nodes.AbstractExpression,
    points: NDArray[np.float64],
    q: nodes.Index,
    *,
    local_facet: int | nodes.AbstractExpression,
    permutation: int | nodes.AbstractExpression = 0,
) -> nodes.AbstractExpression:
    """Evaluate one parent-cell expression at oriented facet points.

    The result depends on the field DOF arrays and has free point index q.
    Use the same q on adjacent cells to combine matching traces.

    For a form, preserve its slots as DOF arguments. For example, sampling
    operator(u, u) gives a restriction operator T at point q. Apply it to any
    coefficient array in the same basis with apply(T, coefficients).
    """
    K = expression.domain
    if not isinstance(K, cells.BasixCell) or K.dimension == 0:
        raise ValueError("Expected a field on a positive-dimensional Basix cell")

    from .discretisation import discretise

    a = expression if isinstance(expression, nodes.Operator) else operator(expression)
    body, arguments = open_scope(discretise(a))
    values = sample_facet(body, K, points, q, local_facet=local_facet, permutation=permutation)

    return operator(values, *arguments) if isinstance(expression, nodes.Operator) else values


def sample_facet(
    body: nodes.AbstractExpression,
    K: cells.BasixCell,
    points: NDArray[np.float64],
    q: nodes.Index,
    *,
    local_facet: int | nodes.AbstractExpression,
    permutation: int | nodes.AbstractExpression = 0,
) -> nodes.AbstractExpression:
    """Read an already discretised expression on an oriented parent facet."""
    if points.ndim != 2 or points.shape[1] != K.dimension - 1 or len(points) == 0:
        raise ValueError("Expected facet points of shape (n, tdim - 1)")

    if np.iscomplexobj(points) or not bool(np.isfinite(points).all()):
        raise ValueError("Expected finite real facet points")

    if q in dict(body.free_indices):
        raise ValueError("Facet point index is already free")

    entity, row = selection(local_facet)
    order, orientation = selection(permutation)
    _, vertices = entity_vertices(K, K.dimension - 1, entity, order)
    parent_points = facet_points(vertices, points)

    def basis(element: _Element, order: int, offset: int | None) -> nodes.AbstractExpression:
        raw = tabulate_grid(element, order, (parent_points,), offset)
        return literals.array(np.moveaxis(_snap(raw), 0, 2))[row, orientation]

    return sample_reference(body, K, q, basis)


def facet_trace(
    expression: nodes.AbstractExpression,
    *,
    local_facet: int | nodes.AbstractExpression,
    permutation: int | nodes.AbstractExpression = 0,
) -> nodes.AbstractExpression:
    """Restrict reference values and gradients before discretisation.

    The first two axes of each linear functional enumerate facets and
    orientations. Fixed selectors narrow the grid to a single row. Runtime
    selectors remain ordinary indices, visible to binding and substitution.
    """
    K = expression.domain
    if not isinstance(K, cells.BasixCell) or K.dimension == 0:
        raise ValueError("Expected a field on a positive-dimensional Basix cell")

    entity, row = selection(local_facet)
    order, orientation = selection(permutation)
    _, vertices = entity_vertices(K, K.dimension - 1, entity, order)
    grid: tuple[int, ...] = vertices.shape[:2]

    def evaluate(e: nodes.AbstractExpression) -> nodes.AbstractExpression | None:
        if e.domain is None:
            return e

        if e.is_pointwise:
            return None

        w = _gradient_base(e)
        if not isinstance(w, nodes.Variable) or w.domain != K:
            raise ValueError(f"Expected a reference field or gradient, got {type(e).__name__}")

        dual = dual_space(w.space)
        assert isinstance(dual, nodes.AbstractSpace)
        space = tensor_product(dual, value_space((*grid, *e.value_shape)))
        # The closed definition is shared by all fields in the same space.
        op = variable(space, ("uflx_basix.facet", operator(e, w), (entity, order)))
        return apply(op, w)[row, orientation]

    return algorithms.top_down(expression, evaluate)


def _facet_basis(
    cell: nodes.AbstractReferenceCell,
    points: NDArray[np.float64],
    bind: _Bind,
    sources: dict[nodes.Variable, TableSource],
) -> Callable[..., nodes.AbstractExpression]:
    """Tabulate all requested facet orientations once per point grid."""

    @cache
    def oriented(
        parent: cells.BasixCell,
        fixed: tuple[int | tuple[()], int | tuple[()]],
        element: _Element,
        order: int,
        offset: int | None,
    ) -> nodes.AbstractExpression:
        facet, vertices = entity_vertices(parent, parent.dimension - 1, *fixed)
        if facet != cell:
            raise ValueError("Trace and integration rule must use the same reference facet")

        grid = facet_points(vertices, points)
        raw = tabulate_grid(element, order, (grid,), offset)
        table = bind(np.moveaxis(_snap(raw), 0, 2), "basis")
        if offset is not None:
            grid = grid[..., offset : offset + element.points.shape[1]]

        sources[table] = BasisTable(literals.array(grid), element_data(element), order)

        return table

    return oriented


def _sample_trace(
    application: nodes.Application,
    definition: nodes.Operator,
    fixed: tuple[types.Construction, ...],
    q: nodes.Index,
    oriented: Callable[..., nodes.AbstractExpression],
) -> nodes.AbstractExpression:
    """Apply the closed functional to the ordinary discrete field expansion."""
    parent = definition.domain
    if not isinstance(parent, cells.BasixCell):
        raise ValueError("Expected a Basix cell for facet evaluation")

    f, p = derived_indices("facet", (application,), 2)

    def basis(element: _Element, order: int, offset: int | None) -> nodes.AbstractExpression:
        return oriented(parent, fixed, element, order, offset)[f, p]

    body = lower_optimised(apply(definition, *application.arguments))
    result = sample_reference(body, parent, q, basis)
    axes = derived_indices("components", (application,), len(result.value_shape))
    return tensors.component_tensor(result[axes], f, p, *axes)


def sample_reference(
    body: nodes.AbstractExpression,
    cell: nodes.AbstractReferenceCell,
    q: nodes.Index,
    basis: Callable[[_Element, int, int | None], nodes.AbstractExpression],
) -> nodes.AbstractExpression:
    """Share derivative tables for each element and projection of the point grid."""
    orders: dict[tuple[_Element, int | None], int] = {}
    uses = {}

    for node in algorithms.walk(body):
        if node.domain != cell:
            continue

        operand = node
        offset = None
        if isinstance(node, nodes.PullBack) and isinstance(node.map, nodes.DomainMap):
            axis = _projection_axis(node.map)
            if axis is None:
                continue

            offset = sum(f.dimension for f in cell.factors[:axis])
            operand = node.expression

        base = _gradient_base(operand)
        if (data := _basis_data(base)) is not None:
            order = len(operand.value_shape) - len(base.value_shape)
            key = (data.native, offset)
            orders[key] = max(order, orders.get(key, 0))
            uses[node] = (base, order, key)

    tables = {(e, offset): basis(e, order, offset) for (e, offset), order in orders.items()}

    @cache
    def read(node: nodes.AbstractExpression) -> nodes.AbstractExpression:
        match node:
            case nodes.Conjugate(x) | nodes.RealPart(x) if x.scalar_type == "real":
                return read(x)
            case _ if node in uses:
                phi, order, key = uses[node]
                dimension = geometry.intrinsic_dimension(phi.domain)
                return _basis_value(phi, tables[key], (q,), dimension, order)
            case _ if node.is_pointwise:
                return map_values(node, read)
            case _ if node.domain is None:
                return node
            case _:
                raise ValueError(f"Expected a discrete reference basis, got {type(node).__name__}")

    return read(body)


def _basis_sampler(
    expression: nodes.IndexSum,
    factor: _Factor | None,
    map_points: Callable[[nodes.DomainMap, nodes.AbstractExpression], nodes.AbstractExpression],
    bind: _Bind,
    sources: dict[nodes.Variable, TableSource],
    bases: Mapping[nodes.Variable, _Element],
) -> Callable[[nodes.DomainMap, nodes.Variable, int, int | None], nodes.AbstractExpression]:
    """Plan derivative orders once and share table rows across all uses in the sum."""
    requests = basis_table_requests(expression, map_points=map_points, bases=bases)
    orders = {(r.point_source, r.element): r.order for r in requests}

    @cache
    def rows(
        element: _Element,
        order: int,
        points: tuple[nodes.AbstractExpression, ...],
        axis: int | None,
        selector_count: int,
    ) -> nodes.Variable:
        # Share the full tabulation across selectors, sides and quadrature indices.
        if factor is not None and axis is not None and len(points) > 1:
            raw = factor(element, points[axis], order)
        else:
            raw = _tabulate(element, order, points, axis)

        # Basix puts derivative order first. Move selector axes ahead of it.
        return bind(np.moveaxis(raw, 0, selector_count), "basis")

    sampled_grid = cache(quadrature.sampled_grid)

    @cache
    def sample(
        mapping: nodes.DomainMap, phi: nodes.Variable, order: int, axis: int | None
    ) -> nodes.AbstractExpression:
        grid = sampled_grid(mapping)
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

        descriptor = _basis_data(phi)
        if descriptor is None:
            descriptor = element_data(bases[phi])

        element = descriptor.native
        axes = qs
        dimension = dim

        if axis is not None:
            factors = mapping.target.factors
            dimension = factors[axis].dimension

            if len(qs) == 1:
                axis = sum(f.dimension for f in factors[:axis])

        if axis is not None and len(qs) > 1:
            axes = (qs[axis],)
            # Equal point sets share storage, but keep distinct free indices.
            axis = points.index(points[axis])

        highest = orders[source, element]
        table = rows(element, highest, points, axis, len(selectors))
        if table not in sources:
            # A factor uses one grid or a slice of a dense point array.
            if len(points) == 1:
                source = points[0]
                if axis is not None:
                    source = literals.array(_literal(source)[..., axis : axis + dimension])

            elif axis is not None:
                source = points[axis]

            sources[table] = BasisTable(source, descriptor, highest)

        data = table[selectors] if selectors else table
        return _basis_value(phi, data, axes, dimension, order)

    return sample


def _is_weight(e: nodes.AbstractExpression) -> bool:
    """Recognise a constant array outside a point map."""
    return (
        isinstance(e, (nodes.Tensor, nodes.Zero))
        and bool(e.value_shape)
        and not bool(e.free_indices)
        and e.domain is None
        and not any(isinstance(n, nodes.Variable) for n in algorithms.walk(e))
    )


def sample_sum(
    expression: nodes.IndexSum,
    cellwise: tuple[nodes.AbstractExpression, ...],
    factor: _Factor | None,
    bind: _Bind,
    sources: dict[nodes.Variable, TableSource],
    bases: Mapping[nodes.Variable, _Element],
) -> tuple[nodes.AbstractExpression, dict[nodes.AbstractExpression, nodes.AbstractExpression]]:
    """Sample a whole grid once, sharing basis and weight tables across all blocks."""
    map_points = cache(_map_points)
    sample = _basis_sampler(expression, factor, map_points, bind, sources, bases)

    @cache
    def parent_grid(mapping: nodes.DomainMap | None, inclusion: nodes.DomainMap) -> nodes.DomainMap:
        if mapping is None or mapping.target != inclusion.source:
            raise ValueError("Expected a sampled reference inclusion")

        grid = quadrature.sampled_points(mapping)
        if grid is None:
            raise NotImplementedError("Expected a dense grid on the reference inclusion")

        points, q, _ = grid
        return geometry.domain_map(
            mapping.source, map_points(inclusion, points)[q], inclusion.target
        )

    @cache
    def facet_basis(
        points: nodes.AbstractExpression, cell: nodes.AbstractReferenceCell
    ) -> Callable[..., nodes.AbstractExpression]:
        return _facet_basis(cell, _literal(points), bind, sources)

    @cache
    def weight(e: nodes.AbstractExpression) -> nodes.AbstractExpression:
        table = bind(_literal(e), "weights")
        sources[table] = e
        return table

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
            case nodes.PullBack(body, nodes.DomainMap() as inclusion) if (
                _product_cell(inclusion) is not None
            ):
                return read(body, mapping)
            case nodes.Integral(body, domain) if is_point_domain(domain):
                return read(body, mapping)

            case nodes.IndexSum(opened=(nodes.Product(w, sample_at_point), (q,))) if (
                mapping is not None and quadrature.sampled_quadrature(e) is not None
            ):
                # A nested measure has its own point map. Its weights belong
                # outside both maps and can share the outer rule's table.
                return tensors.index_sum(read(w) * read(sample_at_point, mapping), q)

            case nodes.PullBack(body, nodes.DomainMap(source) as point) if is_point_domain(source):
                # Nested interpolation can use a separate set of points.
                if mapping is None:
                    if set(dict(point.free_indices)) != point_axes:
                        raise ValueError("Sum indices must match the sampling grid")

                    grids.add(point)

                return read(body, point)

            case nodes.Application(
                nodes.Variable(
                    label=("uflx_basix.facet", nodes.Operator() as definition, tuple() as fixed)
                )
            ):
                grid = quadrature.sampled_points(mapping) if mapping is not None else None
                if grid is None:
                    raise ValueError("Expected a dense grid on the reference facet")

                points, q, cell = grid
                return _sample_trace(e, definition, fixed, q, facet_basis(points, cell))

            case nodes.Variable() if e not in bases and _basis_data(e) is None:
                return e
            case literals.ArrayLiteral():
                return e
            case _ if mapping is None and _is_weight(e):
                return weight(e)
            case _:
                pass

        if e.is_pointwise:
            return map_values(e, lambda child: read(child, mapping))

        if isinstance(e, (nodes.Boolean, nodes.Integer, nodes.Float, nodes.Zero)):
            return e

        axis = None

        if isinstance(e, nodes.PullBack) and isinstance(e.map, nodes.DomainMap):
            axis = _projection_axis(e.map)
            if axis is None:
                parent = parent_grid(mapping, e.map)
                grids.add(parent)
                return read(e.expression, parent)

            e = e.expression

        order = 0
        while isinstance(e, nodes.Gradient):
            order += 1
            e = e.expression

        if isinstance(e, nodes.PullBack) and isinstance(e.map, nodes.Inclusion):
            e = e.expression

        if mapping is None or not (
            isinstance(e, nodes.Variable) and (e in bases or _basis_data(e) is not None)
        ):
            raise ValueError(f"Expected a sampled reference basis, got {type(e).__name__}")

        return sample(mapping, e, order, axis)

    sampled = read(summand)
    if sampled.value_shape:
        # Keep physical value components explicit, independent of the DOF axes.
        shape = tuple(map(_fixed, sampled.value_shape))
        entries = tuple(reduce_tensors(sampled[k]) for k in product(*map(range, shape)))
        sampled = pack_tensor(shape, entries)

    constants = {}

    for invariant in cellwise:
        for point in grids:
            if point.target == invariant.domain:
                x = optimise(read(invariant, point))
                if bool(x.free_indices):
                    constants[x] = value_substitution({q: 0 for q, _ in x.free_indices})(x)

    return sampled, constants
