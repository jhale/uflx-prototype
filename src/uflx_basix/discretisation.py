# SPDX-License-Identifier: MIT
"""Discretise a real UFLx form by expanding its fields in a reference basis.

Use one DOF axis per spatial factor. Mixed arguments keep their slot tree
until tabulation, when each nonzero block becomes a tensor expression.
"""

from collections.abc import Iterator, Mapping
from functools import cache, reduce
from itertools import product
from operator import mul
from typing import NamedTuple, cast

import numpy as np
from numpy import ones
from numpy.typing import NDArray

from uflx import algorithms, calculus, geometry, nodes, passes, tensors, types
from uflx._src.extension import (
    argument_leaves,
    derived_indices,
    entry_function,
    in_core_normal_form,
    is_point_domain,
    is_statically_empty_sum,
    map_argument,
    map_values,
    pack_tensor,
)
from uflx.arithmetic import zero
from uflx.binding import open_scope, value_substitution
from uflx.forms import form, function, value_space
from uflx.optimisation import (
    check_multilinear,
    group_reductions,
    lower_optimised,
    optimise,
    reduce_tensors,
    simplify,
)
from uflx.tensors import index_sum
from uflx_extensions import literals, quadrature

from ._sampling import BasisTables as BasisTables
from ._sampling import ProductEvaluation, sample_cell, sample_products, sample_sum
from .basis import BasixBasis, _factors, _fixed, _gradient_base, _product_components
from .cells import BasixCell


def _shape(field: nodes.Function, factorise: bool) -> tuple[int, ...]:
    factors, shape = _factors(field, factorise)
    return (*(f.element_data[0].native.dim for f in factors), *shape)


def dofs(field: nodes.Function, *, factorise: bool = False) -> nodes.Function:
    """Return the array associated with a free finite element field."""
    return function(value_space(_shape(field, factorise)), ("dofs", field))


def _coefficient(
    field: nodes.Function,
    factorise: bool,
    coefficients: Mapping[nodes.Function, nodes.AbstractExpression] | None,
) -> nodes.AbstractExpression:
    if coefficients is not None and field in coefficients:
        return coefficients[field]

    return dofs(field, factorise=factorise)


class _Weights(NamedTuple):
    """Contract coefficient DOFs or select a basis column with free output axes."""

    data: nodes.AbstractExpression | None
    sums: tuple[nodes.Index, ...]

    def apply(
        self, basis: nodes.AbstractExpression, component: tuple[int, ...] = ()
    ) -> nodes.AbstractExpression:
        if self.data is None:
            return basis

        entries = (*self.sums, *component)
        factor = reduce_tensors(self.data[entries]) if entries != () else self.data
        return index_sum(factor * basis, *self.sums)


class _DenseBasis(NamedTuple):
    """A scalar cell basis shared by all components of a DOF array."""

    weights: _Weights
    axis: nodes.Index
    basis: BasixBasis

    def evaluate(
        self, cell: nodes.Inclusion, shape: tuple[int, ...], rank: int
    ) -> nodes.AbstractExpression:
        """Only the basis depends on the reference point, including for the Jacobian."""
        column: nodes.AbstractExpression = geometry.pull_back(self.basis, cell)
        for _ in shape[rank:]:
            column = calculus.gradient(column, cell.source)

        entries = []
        for entry in product(*map(range, shape)):
            weight = column[self.axis, *entry[rank:]]
            entries.append(self.weights.apply(weight, entry[:rank]))

        return pack_tensor(shape, tuple(entries))


class _ProductBasis(NamedTuple):
    """A DOF array contracted against one scalar basis per factor."""

    weights: _Weights
    axes: tuple[nodes.Index, ...]
    columns: tuple[nodes.PullBack, ...]
    dimensions: tuple[int, ...]

    def derivative(self, shape: tuple[int, ...], rank: int) -> nodes.AbstractExpression:
        """Differentiate only the factors selected by the trailing gradient axes."""

        @cache
        def column(k: int, directions: tuple[int, ...]) -> nodes.AbstractExpression:
            projected = self.columns[k]
            assert isinstance(projected.expression, BasixBasis)

            axis = projected.expression.space.domain
            assert isinstance(axis, BasixCell)

            basis: nodes.AbstractExpression = projected.expression
            for _ in directions:
                basis = calculus.gradient(basis, axis)

            return geometry.pull_back(basis, projected.map)[self.axes[k], *directions]

        entries = []
        for component, derivatives in _product_components(shape, rank, self.dimensions):
            factors = (column(k, directions) for k, directions in enumerate(derivatives))
            weight = reduce(mul, factors)
            entries.append(self.weights.apply(weight, component))

        return pack_tensor(shape, tuple(entries))


def discretise(
    a: nodes.Form,
    *,
    factorise: bool = False,
    coefficients: Mapping[nodes.Function, nodes.AbstractExpression] | None = None,
) -> nodes.Form:
    """Replace each argument leaf by its DOF array, preserving the slot tree.

    Pull back named-domain forms with uflx_basix.reconstruction.pull_back first.
    Keep reference integrals exact. Free Basix fields, including geometry,
    become tensor-valued functions identified by dofs(field). Supply coefficients
    to override individual arrays. Domain-independent parameters stay free.
    With factorise=True, expose the DOF axes of native tensor products.
    Field arguments of trace functionals receive the same basis expansions.
    Already sampled forms retain their point maps and reduction axes.
    """
    # Coefficient data may itself refer to DOFs from the cached opening.
    if coefficients is not None and any(f in coefficients for f in a.bound()):
        raise ValueError("Use partial to supply a form argument")

    body, slots = _discretise(open_scope(a), factorise, coefficients, {})
    return form(body, *slots)


def _real_argument(field: nodes.Function | nodes.Conjugate) -> nodes.Function:
    if not isinstance(field, nodes.Function):
        raise ValueError("Expected real function arguments")

    return field


def _point_maps(
    body: nodes.AbstractExpression, *, validate: bool = False
) -> Iterator[nodes.DomainMap]:
    for node in algorithms.walk(body):
        if (
            isinstance(node, nodes.PullBack)
            and isinstance(node.map, nodes.DomainMap)
            and is_point_domain(node.map.source)
        ):
            if validate and not in_core_normal_form(node.expression):
                raise ValueError("Expected a reference integrand in core normal form")

            yield node.map


def _discretise(
    opened: types.OpenForm,
    factorise: bool,
    coefficients: Mapping[nodes.Function, nodes.AbstractExpression] | None,
    direct: Mapping[nodes.Function, tuple[nodes.Index, ...]],
) -> types.OpenForm:
    body, fields = opened
    if not isinstance(body, nodes.IndexSum) or next(_point_maps(body), None) is None:
        body = lower_optimised(body)

    replacements: dict[nodes.AbstractExpression, nodes.AbstractExpression] = {}
    dense: dict[nodes.AbstractExpression, _DenseBasis] = {}
    products: dict[nodes.AbstractExpression, _ProductBasis] = {}

    def expand(
        field: nodes.Function,
        data: nodes.AbstractExpression,
        output: tuple[nodes.Index, ...] | None = None,
    ) -> None:
        factors, _ = _factors(field, factorise)

        # Expand the coefficient read itself, including on a packed topology.
        value: nodes.AbstractExpression = (
            field if field.mapped_space is None else geometry.reference_value(field)
        )

        if output is None:
            axes = derived_indices("local_dof", (data,), len(factors))
            weights = _Weights(data, axes)
        else:
            axes, components = output[: len(factors)], output[len(factors) :]
            weights = _Weights(_columns(data, components) if components != () else None, ())

        if len(factors) == 1:
            basis = BasixBasis(factors[0], 0)
            phi = basis[axes]

            if len(basis.value_shape) == 1 and in_core_normal_form(data):
                dense[value] = _DenseBasis(weights, axes[0], basis)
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
            dimensions = []
            start = 0

            for space in factors:
                if not isinstance(space.domain, BasixCell):
                    raise ValueError("Expected reference cell factors")

                dimensions.append(space.domain.dimension)
                stop = start + space.domain.dimension
                coordinates = tensors.tensor(tuple(x[k] for k in range(start, stop)))
                projection = geometry.domain_map(domain, coordinates, space.domain)
                start = stop
                projected.append(geometry.pull_back(BasixBasis(space, 0), projection))

            phi = reduce(mul, (c[i] for c, i in zip(projected, axes, strict=True)))
            if all(len(c.value_shape) == 1 for c in projected):
                products[value] = _ProductBasis(weights, axes, tuple(projected), tuple(dimensions))

        replacements[value] = weights.apply(phi)

    def argument(field: nodes.Function | nodes.Conjugate) -> nodes.Function:
        field = _real_argument(field)
        result = dofs(field, factorise=factorise)
        expand(field, result, direct.get(field))
        return result

    slots = tuple(map_argument(argument, entry) for entry in fields)
    bound = {f for entry in fields for f in argument_leaves(entry)}

    if coefficients is not None:
        if any(f in coefficients for f in bound):
            raise ValueError("Use partial to supply a form argument")

        for field, data in coefficients.items():
            shape = _shape(field, factorise)
            if data.value_shape != shape or data.domain is not None:
                raise ValueError(f"Expected a coefficient array of shape {shape}")

    for node in algorithms.walk(body):
        if isinstance(node, nodes.Function) and node not in bound and node.domain is not None:
            expand(node, _coefficient(node, factorise, coefficients))

    substitute = value_substitution(replacements)

    if isinstance(body, nodes.Integral):
        return types.OpenForm(lower_optimised(substitute(body)), slots)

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

        if isinstance(base, nodes.PullBack) and isinstance(base.map, nodes.Inclusion):
            if base.expression in dense:
                return dense[base.expression].evaluate(base.map, shape, len(base.value_shape))

        if base is not node and base in products:
            basis = products[base]
            if shape[-1] == sum(basis.dimensions):
                return basis.derivative(shape, len(base.value_shape))

        value = lower_optimised(substitute(node))

        if not bool(shape):
            return value

        return pack_tensor(
            shape,
            tuple(reduce_tensors(value[indices]) for indices in product(*map(range, shape))),
        )

    return types.OpenForm(lower_operand(body), slots)


def _output_axes(data: nodes.Function) -> tuple[nodes.Index, ...]:
    return derived_indices("output", (data,), len(data.value_shape))


def _columns(
    arg: nodes.AbstractExpression, axes: tuple[nodes.Index, ...]
) -> nodes.AbstractExpression:
    """Apply one canonical basis per axis without a flattened product identity."""
    inner = derived_indices("column", (arg,), len(axes))

    return tensors.component_tensor(
        reduce(
            mul,
            (
                tensors.identity(_fixed(n))[i, j]
                for n, i, j in zip(arg.value_shape[-len(axes) :], axes, inner, strict=True)
            ),
        ),
        *inner,
    )


def tabulate_blocks(
    a: nodes.Form,
    *,
    rule: tuple[NDArray[np.float64], NDArray[np.float64]] | None = None,
    cellwise: tuple[nodes.AbstractExpression, ...] = (),
    basis_tables: BasisTables | None = None,
) -> tuple[
    dict[tuple[nodes.Function, ...], nodes.AbstractExpression],
    dict[nodes.Function, NDArray[np.float64]],
]:
    """Sample a discrete sum and expose one tensor per nonzero combination of slots.

    For an unsampled discrete cell or facet integral, supply a fixed dense
    rule as (points, weights) on the integration cell. Each facet trace
    evaluates the parent basis at the corresponding oriented points.
    Nested integrals on the same cell reuse the rule. Grid overrides
    require a sampled sum.

    For a subentity inclusion and dense rule, sample the parent basis
    and its reference derivatives at the mapped points. The lowered form
    already contains the change of measure.

    Block keys use the DOF functions from ``a.opened.arguments``, in slot order.
    The second result maps free table functions to basis and weight arrays. In the native
    Basix layout, snap basis entries within 16 double-precision epsilons
    of zero or signed unity to those values. Expressions in
    cellwise must be constant across the cell. Evaluate each at the first
    point when it occurs in the simplified block. Pass basis_tables to reuse
    factor rows already sampled for free fields on this grid.
    """
    tables: dict[nodes.Function, NDArray[np.float64]] = {}

    def bind(data: NDArray[np.float64], name: str) -> nodes.AbstractExpression:
        if bool(tables) or name == "basis":
            name = f"{name}{len(tables)}"

        t = function(value_space(data.shape), name)
        tables[t] = data
        return t

    body, arguments = a.opened
    if rule is not None:
        if not isinstance(body, nodes.Integral) or cellwise != () or basis_tables is not None:
            raise ValueError("A direct rule requires a single cell integral without grid overrides")

        # Interpolation samples its own points independently of the integration rule.
        if next(_point_maps(body), None) is not None:
            body = quadrature.apply_quadrature(body, *rule)

    if rule is None or not isinstance(body, nodes.Integral):
        expression = _quadrature_sum(body)
        sampled, constants = sample_sum(expression, cellwise, basis_tables, bind)
    else:
        expression = sample_cell(body, rule, bind)
        sampled, _ = expression.opened
        constants: dict[nodes.AbstractExpression, nodes.AbstractExpression] = {}

    slots = [tuple(entry_function(x) for x in argument_leaves(slot)) for slot in arguments]
    axes = {f: _output_axes(f) for slot in slots for f in slot}
    results = {}

    for block in product(*slots):
        replacements = {
            f: _columns(f, indices) if f in block else zero(f.value_shape, (), (), "real")
            for f, indices in axes.items()
        }

        selected = value_substitution(replacements)(sampled)
        outputs = tuple(i for f in block for i in axes[f])
        value = _assemble(expression, selected, constants, outputs)

        if value is not None:
            results[block] = value

    return results, tables


def _orientations(
    a: nodes.Form,
    factorise: bool,
    coefficients: Mapping[nodes.Function, nodes.AbstractExpression] | None,
) -> tuple[nodes.AbstractExpression, ...]:
    """The sign of a regular square chart's Jacobian is constant on the cell."""
    denominators = {
        e.denominator
        for e in algorithms.walk(a.opened.body)
        if isinstance(e, nodes.Division) and isinstance(e.denominator, nodes.Determinant)
    }
    if not bool(denominators):
        return ()

    charts = dict.fromkeys(
        f.domain for f in (*a.bound(), *a.free_functions) if isinstance(f.domain, nodes.Chart)
    )
    signs = []

    for chart in charts:
        x = chart.expression
        if not isinstance(x.domain, BasixCell) or x.value_shape != (x.domain.dimension,):
            continue

        det = tensors.determinant(calculus.gradient(x, x.domain))
        if det in denominators:
            sign = form(abs(det) / det)
            local = discretise(sign, factorise=factorise, coefficients=coefficients)
            signs.append(local.opened.body)

    return tuple(signs)


def discretise_blocks(
    a: nodes.Form,
    *,
    factorise: bool = False,
    coefficients: Mapping[nodes.Function, nodes.AbstractExpression] | None = None,
    cellwise: tuple[nodes.AbstractExpression, ...] | None = None,
    transform: ProductEvaluation | None = None,
) -> dict[tuple[nodes.Function, ...], nodes.AbstractExpression]:
    """Discretise a sampled multilinear form with fixed tables and direct basis columns.

    Each nonzero block selects one field per argument slot in the opened form.
    Contributions from different quadrature grids add within each block.
    Free fields become dofs(field, factorise=factorise), as in discretise.
    Bind those arrays in the desired order with uflx.forms.form.

    By default, preintegrate the orientation of regular square charts. Supply
    cellwise to specify the invariants explicitly. For a factorised basis,
    transform may construct a separable array expression from the input DOFs,
    one matrix per axis and a component tuple.
    """
    if bool(a.free_indices) or a.scalar_type != "real":
        raise ValueError("Expected a real form with no free indices")

    terms = group_reductions(a.opened.body)
    if any(is_statically_empty_sum(term) for term in terms):
        raise ValueError("Expected nonempty quadrature arrays")

    check_multilinear(a)

    if cellwise is None:
        cellwise = _orientations(a, factorise, coefficients)

    inputs: dict[nodes.Function, nodes.AbstractExpression] = {}
    if factorise and transform is not None:
        inputs = {
            field: _coefficient(field, factorise, coefficients)
            for field in a.free_functions
            if field.domain is not None
        }

    results: dict[tuple[nodes.Function, ...], nodes.AbstractExpression] = {}

    for term in terms:
        points = set(_point_maps(term, validate=True))
        tables = None
        if bool(inputs) and transform is not None and len(points) == 1:
            (point,) = points
            term, tables = sample_products(term, point, inputs, transform)

        grid = types.OpenForm(term, a.opened.arguments)
        blocks = _discretise_grid(grid, factorise, coefficients, cellwise, tables)
        for block, value in blocks.items():
            results[block] = results[block] + value if block in results else value

    return results


def _discretise_grid(
    a: types.OpenForm,
    factorise: bool,
    coefficients: Mapping[nodes.Function, nodes.AbstractExpression] | None,
    cellwise: tuple[nodes.AbstractExpression, ...],
    basis_tables: BasisTables | None,
) -> dict[tuple[nodes.Function, ...], nodes.AbstractExpression]:
    """Expose the argument basis axes directly on one quadrature grid."""
    slots = [tuple(map(_real_argument, argument_leaves(slot))) for slot in a.arguments]
    fields = tuple(f for slot in slots for f in slot)
    if coefficients is not None and any(f in coefficients for f in fields):
        raise ValueError("Use partial to supply a form argument")

    if len(fields) > len(slots):
        # A quadrature grid can cover only part of a mixed form.
        present = set(algorithms.walk(a.body))
        slots = [tuple(f for f in slot if f in present) for slot in slots]

    axes = {f: _output_axes(dofs(f, factorise=factorise)) for slot in slots for f in slot}
    results = {}

    for block in product(*slots):
        body = a.body
        inactive = {f: zero(f.value_shape, (), (), f.scalar_type) for f in axes if f not in block}

        if bool(inactive):
            # Project inside the reduction so simplification cannot move a sign
            # or a constant outside the quadrature sum.
            summand, indices = _quadrature_sum(body).opened
            selected = simplify(value_substitution(inactive)(summand))
            if isinstance(selected, nodes.Zero):
                continue

            body = index_sum(selected, *indices)

        local = _discretise(types.OpenForm(body, block), factorise, coefficients, axes)
        expression = _quadrature_sum(local.body)
        sampled, constants = sample_sum(
            expression, cellwise, basis_tables, lambda data, _: literals.array(data)
        )
        outputs = tuple(i for f in block for i in axes[f])
        value = _assemble(expression, sampled, constants, outputs)

        if value is not None:
            results[block] = value

    return results


def _quadrature_sum(body: nodes.AbstractExpression) -> nodes.IndexSum:
    expression = passes.expand_applications(body)
    if not isinstance(expression, nodes.IndexSum):
        raise ValueError("Expected one sampled quadrature sum")

    return expression


def _assemble(
    expression: nodes.IndexSum,
    selected: nodes.AbstractExpression,
    constants: Mapping[nodes.AbstractExpression, nodes.AbstractExpression],
    outputs: tuple[nodes.Index, ...],
) -> nodes.AbstractExpression | None:
    value = optimise(selected)
    if bool(constants):
        value = value_substitution(constants)(value)

    if isinstance(value, nodes.Zero):
        return None

    summand, indices = expression.opened

    # A cellwise substitution can remove the last use of a quadrature axis.
    for q, size in summand.free_indices:
        if q not in dict(value.free_indices):
            value = literals.array(ones(_fixed(size)))[q] * value

    extra = derived_indices("result", (expression,), len(value.value_shape))
    integrand = tensors.component_tensor(value[extra], *outputs, *extra)

    return index_sum(integrand, *indices)


def tabulate(
    a: nodes.Form,
    *,
    rule: tuple[NDArray[np.float64], NDArray[np.float64]] | None = None,
) -> tuple[nodes.AbstractExpression, dict[nodes.Function, NDArray[np.float64]]]:
    """Expose the DOF axes of a sampled form or a cell integral with a fixed rule."""
    if any(isinstance(slot, tuple) for slot in a.opened.arguments):
        raise ValueError("Select a dense argument block before tabulation")

    results, tables = tabulate_blocks(a, rule=rule)
    if not bool(results):
        shape = tuple(n for f in a.bound() for n in f.value_shape) + a.value_shape
        return zero(shape, (), (), "real"), tables

    (expr,) = results.values()
    return expr, tables
