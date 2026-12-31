# SPDX-License-Identifier: MIT
"""Discretise and tabulate real finite element forms.

Use discretise on a reference form, or try by_composition on a
physical form. Use tabulate_form to keep mixed argument slots or tabulate
to select basis columns and return blocks directly.
"""

from collections.abc import Callable, Iterator, Mapping
from functools import cache, reduce
from itertools import product
from operator import mul
from typing import NamedTuple, cast

import numpy as np
from numpy import ones
from numpy.typing import NDArray

from uflx import algorithms, calculus, geometry, nodes, passes, tensors, types
from uflx._src.extension import (
    allowed_in_core_normal_form,
    argument_leaves,
    basis_columns,
    derived_indices,
    explicit_form,
    in_core_normal_form,
    is_point_domain,
    is_statically_empty_sum,
    map_argument,
    map_values,
    multilinear_body,
    pack_tensor,
    value_operands,
    walk_graph,
)
from uflx.arithmetic import zero
from uflx.binding import open_scope, value_substitution
from uflx.forms import form, function, value_space
from uflx.optimisation import group_reductions, optimise, reduce_tensors, simplify
from uflx.tensors import index_sum
from uflx_extensions import literals

from . import spaces
from ._sampling import BasisTables as BasisTables
from ._sampling import ProductEvaluation, TableSource, sample_products, sum_sampler
from .basis import (
    BasixBasis,
    _dof_space,
    _factors,
    _fixed,
    _gradient_base,
    _product_components,
    _projected_bases,
)
from .bindings import Tables, _cell_arguments
from .cells import BasixCell
from .spaces import cell_fields


def dofs(field: nodes.Function, *, factorise: bool = False) -> nodes.Function:
    """Return the array associated with a free finite element field."""
    if isinstance(field.domain, nodes.Domain):
        raise ValueError(
            "Choose a parametrised domain before discretising fields on a named domain"
        )

    if field.domain is None:
        raise ValueError("Expected a field")

    return function(_dof_space(field.space, factorise), ("dofs", field))


def compose(outer: nodes.Form, /, *operators: types.Argument[nodes.Form]) -> nodes.Form:
    """Precompose each argument with a unary form, preserving mixed slots.

    For instance, ``compose(a, B, B)`` takes independent inputs p and q and
    evaluates a(B(p), B(q)). Supply a tuple of forms for a mixed slot.
    """
    if len(operators) != len(outer.argument_spaces):
        raise ValueError("Expected one operator per argument slot")

    if operators == ():
        return outer

    def opened(
        op: types.Argument[nodes.Form],
    ) -> tuple[
        types.Argument[nodes.AbstractExpression], types.Argument[nodes.Function | nodes.Conjugate]
    ]:
        if isinstance(op, tuple):
            parts = tuple(map(opened, op))
            return tuple(v for v, _ in parts), tuple(d for _, d in parts)

        if not isinstance(op, nodes.Form) or op.arity != 1 or len(op.argument_spaces) != 1:
            raise ValueError("Expected a unary form")

        # Open each occurrence separately, even when the same form is used twice.
        value, (argument,) = open_scope(op)
        return value, argument

    pairs = tuple(map(opened, operators))
    body = outer.expand_application(tuple(v for v, _ in pairs))
    return form(body, *(d for _, d in pairs))


def _expand_coefficients(
    body: nodes.AbstractExpression, fields: tuple[nodes.Function, ...], factorise: bool
) -> nodes.AbstractExpression:
    """Apply the basis of each free field to its own arrays, keeping parameters free."""
    replacements = {}
    for field in fields:
        if field.domain is None:
            continue

        data = tuple(dofs(f, factorise=factorise) for f in cell_fields(field))
        argument = data[0] if len(data) == 1 else data
        B = spaces.basis(field.space, factorise=factorise)
        replacements[field] = B.expand_application((argument,))

    return value_substitution(replacements)(body)


def by_composition(a: nodes.Form, *, factorise: bool = False) -> nodes.Form:
    """Discretise a form by composing its slots with their local bases.

    Start with a physical integral or a reference form. The result is a lowered
    reference form on arrays, ready for optimisation and quadrature. Mixed
    slots stay together on each cell. With factorise=True, expose the DOF
    axes of native tensor products. For explicitly chosen bases use compose.
    """
    inputs = {}

    def expand(space: nodes.AbstractSpace) -> nodes.AbstractExpression:
        value, (data,) = open_scope(spaces.basis(space, factorise=factorise))
        inputs[value] = data if isinstance(data, tuple) else (data,)
        return value

    values = tuple(map_argument(expand, slot) for slot in a.argument_spaces)
    arguments = _cell_arguments(values, inputs.__getitem__)
    body = a.expand_application(values)

    # Keep the slots open through lowering. Fix physical DOFs before
    # differentiating, then expand the coordinates exposed by pull-back.
    local = _expand_coefficients(body, a.free_functions, factorise)
    physical = passes.apply_derivatives(local)
    reference = passes.expand_pull_backs(passes.expand_integrals(physical))
    fields = form(reference).free_functions
    expanded = _expand_coefficients(reference, fields, factorise)
    return form(passes.lower(expanded), *arguments)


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
    """Expand a reference form in basis functions, preserving its argument slots.

    Use passes.lower on a specialised physical form first. Discretisation
    expands derivatives of the inserted basis functions and preserves the
    scalar arithmetic. Apply optimisation.optimise to the result to simplify it.

    Each argument leaf becomes a DOF array.
    Reference integrals stay exact. Free Basix fields, including geometry,
    become tensor-valued functions identified by dofs(field). Supply coefficients
    to override individual arrays. Domain-independent parameters stay free.
    On a topology of several cells, each argument group has one copy per cell.
    Use spaces.cell_fields to identify individual coefficient arrays.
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


def _reference_fields(body: nodes.AbstractExpression) -> tuple[nodes.Function, ...]:
    """Collect fields while checking that all evaluations are on reference domains."""

    def operands(node: nodes.AbstractExpression) -> tuple[nodes.AbstractExpression, ...]:
        # A reference coefficient identifies its physical field without evaluating it.
        if isinstance(node, nodes.ReferenceValue) and node.coefficient_space is not None:
            return ()

        return value_operands(node)

    fields = []
    for node in walk_graph((body,), operands):
        domain = node.integration_domain if isinstance(node, nodes.Integral) else node.domain
        if domain is not None and any(
            isinstance(d, nodes.ParametrisedDomain | nodes.Domain) for d in argument_leaves(domain)
        ):
            raise ValueError(
                "Expected a reference form. Pull back physical integrals and fields "
                "before discretise using passes.expand_integrals and passes.expand_pull_backs "
                "or passes.lower."
            )

        field = node.expression if isinstance(node, nodes.ReferenceValue) else node
        if isinstance(field, nodes.Function) and field.domain is not None:
            fields.append(field)

    return tuple(fields)


def _point_maps(body: nodes.AbstractExpression) -> Iterator[nodes.DomainMap]:
    def point_map(e: nodes.AbstractExpression) -> nodes.DomainMap | None:
        match e:
            case nodes.PullBack(_, nodes.DomainMap(source) as mapping) if is_point_domain(source):
                return mapping
            case _:
                return None

    for node in algorithms.walk(body):
        if not isinstance(node, nodes.PullBack) or (mapping := point_map(node)) is None:
            continue

        # Check the integrand, excluding the sampling maps of nested measures.
        if any(
            not allowed_in_core_normal_form(e) and point_map(e) is None
            for e in algorithms.walk(node.expression)
        ):
            raise ValueError("Expected a reference integrand in core normal form")

        yield mapping


def _discretise(
    opened: types.OpenForm,
    factorise: bool,
    coefficients: Mapping[nodes.Function, nodes.AbstractExpression] | None,
    direct: Mapping[nodes.Function, tuple[nodes.Index, ...]],
) -> types.OpenForm:
    body, arguments = opened
    fields = _reference_fields(body)
    arguments = _cell_arguments(arguments, cell_fields)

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
            weights = _Weights(basis_columns(data, components) if components != () else None, ())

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

            projected = _projected_bases(factors, domain)
            phi = reduce(mul, (c[i] for c, i in zip(projected, axes, strict=True)))
            if all(len(c.value_shape) == 1 for c in projected):
                dimensions = tuple(f.domain.dimension for f in factors)
                products[value] = _ProductBasis(weights, axes, projected, dimensions)

        replacements[value] = weights.apply(phi)

    def argument(field: nodes.Function | nodes.Conjugate) -> nodes.Function:
        field = _real_argument(field)
        result = dofs(field, factorise=factorise)
        expand(field, result, direct.get(field))
        return result

    slots = tuple(map_argument(argument, entry) for entry in arguments)
    bound = {f for entry in arguments for f in argument_leaves(entry)}

    if coefficients is not None:
        if any(f in coefficients for f in bound):
            raise ValueError("Use partial to supply a form argument")

        for field, data in coefficients.items():
            shape = _dof_space(field.space, factorise).value_shape
            if data.value_shape != shape or data.domain is not None:
                raise ValueError(f"Expected a coefficient array of shape {shape}")

    for field in fields:
        if field in bound:
            continue

        # A packed field appears under a cell inclusion. Match that whole read
        # so a trace on cell i never expands the basis on a neighbouring cell.
        local = cell_fields(field)
        if len(local) == 1:
            expand(field, _coefficient(field, factorise, coefficients))
            continue

        value = field if field.mapped_space is None else geometry.reference_value(field)
        for i, cell_field in enumerate(local):
            if cell_field not in bound:
                expand(cell_field, _coefficient(cell_field, factorise, coefficients))

            read = geometry.pull_back(value, value.domain[i])
            replacements[read] = replacements[cell_field]

    substitute = value_substitution(replacements)

    if isinstance(body, nodes.Integral):
        return types.OpenForm(passes.lower(substitute(body)), slots)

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

        value = passes.lower(substitute(node))

        if not bool(shape):
            return value

        return pack_tensor(
            shape,
            tuple(reduce_tensors(value[indices]) for indices in product(*map(range, shape))),
        )

    return types.OpenForm(lower_operand(body), slots)


def _output_axes(data: nodes.Function) -> tuple[nodes.Index, ...]:
    return derived_indices("output", (data,), len(data.value_shape))


def _orientations(
    a: nodes.Form,
    factorise: bool,
    coefficients: Mapping[nodes.Function, nodes.AbstractExpression] | None,
) -> tuple[nodes.AbstractExpression, ...]:
    """The sign of a regular square map's Jacobian is constant on the cell."""
    denominators = {
        e.denominator
        for e in algorithms.walk(a.opened.body)
        if isinstance(e, nodes.Division) and isinstance(e.denominator, nodes.Determinant)
    }
    if not bool(denominators):
        return ()

    domains = dict.fromkeys(
        f.domain
        for f in (*a.bound(), *a.free_functions)
        if isinstance(f.domain, nodes.ParametrisedDomain)
    )
    signs = []

    for domain in domains:
        x = domain.expression
        if not isinstance(x.domain, BasixCell) or x.value_shape != (x.domain.dimension,):
            continue

        det = tensors.determinant(calculus.gradient(x, x.domain))
        if det in denominators:
            sign = form(abs(det) / det)
            local = discretise(sign, factorise=factorise, coefficients=coefficients)
            signs.append(local.opened.body)

    return tuple(signs)


def _table_binder(
    tables: dict[nodes.Function, literals.ArrayLiteral],
    reserved: set[nodes.Function],
) -> Callable[[NDArray[np.float64], str], nodes.Function]:
    """Name tables in first-use order without capturing user inputs."""

    def bind(data: NDArray[np.float64], name: str) -> nodes.Function:
        space = value_space(data.shape)
        i = len(tables)
        t = function(space, f"{name}{i}" if i > 0 or name == "basis" else name)
        while t in reserved or t in tables:
            i += 1
            t = function(space, f"{name}{i}")

        tables[t] = literals.array(data)
        return t

    return bind


def tabulate_form(
    a: nodes.Form | nodes.Partial,
    *,
    factorise: bool = False,
    coefficients: Mapping[nodes.Function, nodes.AbstractExpression] | None = None,
    cellwise: tuple[nodes.AbstractExpression, ...] | None = None,
) -> tuple[nodes.Form, Tables]:
    """Tabulate a sampled form while retaining its ordered argument groups.

    Each field becomes a DOF array. Already discrete arguments retain their
    shapes. Bind the returned tables as inputs or fix them with value_substitution.
    tables.sources maps each table to its basis request or weights.
    Use uflx.optimisation.extract_blocks when individual tensors are needed.
    """
    a = explicit_form(a)
    if coefficients is not None and any(f in coefficients for f in a.bound()):
        raise ValueError("Use partial to supply a form argument")

    body, arguments = open_scope(a)

    def array(entry: nodes.Function | nodes.Conjugate) -> nodes.Function:
        field = _real_argument(entry)
        return dofs(field, factorise=factorise) if field.domain is not None else field

    # Sampling the open body treats all arguments as coefficients. There is
    # just one scalar or tensor value per grid, independent of the slot sizes.
    values, tables = tabulate(
        form(body), factorise=factorise, coefficients=coefficients, cellwise=cellwise
    )

    slots = map_argument(array, arguments)
    return form(values[()], *slots), tables


def tabulate(
    a: nodes.Form | nodes.Partial,
    *,
    factorise: bool = False,
    coefficients: Mapping[nodes.Function, nodes.AbstractExpression] | None = None,
    cellwise: tuple[nodes.AbstractExpression, ...] | None = None,
    transform: ProductEvaluation | None = None,
) -> tuple[dict[tuple[nodes.Function, ...], nodes.AbstractExpression], Tables]:
    """Tabulate a sampled form into tensor blocks and shared tables.

    Keys select one function from each slot of ``a.opened.arguments`` in
    argument order. An ordinary form has the single key ``a.bound()`` and a
    functional has the key ``()``. Zero blocks retain their full tensor shape.

    Supply a quadrature functional with ``partial`` or use ``apply_quadrature``
    on reference integrals. Only the remaining arguments must be multilinear.
    Field arguments select basis columns directly. Arguments already expanded
    by ``discretise`` select columns of DOF arrays. Contributions from different
    quadrature grids add within each block.

    Free fields become ``dofs(field, factorise=factorise)`` unless overridden
    by ``coefficients``. For product bases, ``transform`` can represent a
    separable evaluation with fixed factor matrices. By default, evaluate
    regular square maps' orientation once per cell. Supply ``cellwise`` to
    choose the invariants explicitly.

    tables.sources maps each table to its basis request or weights.
    Apply ``value_substitution(tables)`` to fix weights and basis tables,
    or bind their keys as inputs and supply each literal's ``values`` at runtime.
    """
    a = explicit_form(a)
    if bool(a.free_indices) or a.scalar_type != "real":
        raise ValueError("Expected a real form with no free indices")

    body = multilinear_body(a)
    slots = a.opened.slots
    arrays = {f: dofs(f, factorise=factorise) if f.domain is not None else f for f in a.bound()}
    if coefficients is not None and any(f in coefficients for f in arrays):
        raise ValueError("Use partial to supply a form argument")

    # The Cartesian product includes the empty key for a functional.
    blocks: dict[tuple[nodes.Function, ...], nodes.AbstractExpression] = {}
    for key in product(*slots):
        shape = tuple(n for f in key for n in arrays[f].value_shape) + a.value_shape
        blocks[key] = zero(shape, (), (), "real")

    if isinstance(body, nodes.Zero):
        return blocks, Tables({}, {})

    has_fields = any(f.domain is not None for f in (*arrays, *a.free_functions))
    terms = group_reductions(body)
    if any(is_statically_empty_sum(term) for term in terms):
        raise ValueError("Expected nonempty quadrature arrays")

    if cellwise is None:
        cellwise = _orientations(a, factorise, coefficients) if has_fields else ()

    reserved = set(a.free_functions)
    if coefficients is not None:
        for data in coefficients.values():
            reserved.update(form(data).free_functions)

    tables: dict[nodes.Function, literals.ArrayLiteral] = {}
    sources: dict[nodes.Function, TableSource] = {}
    bind = _table_binder(tables, reserved)
    axes = {f: _output_axes(data) for f, data in arrays.items()}
    inputs: dict[nodes.Function, nodes.AbstractExpression] = {}
    if factorise and transform is not None:
        inputs = {
            field: _coefficient(field, factorise, coefficients)
            for field in a.free_functions
            if field.domain is not None
        }

    for term in terms:
        basis = None
        if has_fields:
            points = set(_point_maps(term))
            basis = BasisTables(term)
            if bool(inputs) and transform is not None and len(points) == 1:
                (point,) = points
                term = sample_products(term, point, inputs, transform, basis)

        sample = sum_sampler(term, cellwise, basis, bind, sources)
        contributions = _grid(term, slots, axes, sample, has_fields, factorise, coefficients)
        for key, value in contributions.items():
            previous = blocks[key]
            blocks[key] = value if isinstance(previous, nodes.Zero) else previous + value

    return blocks, Tables(tables, sources)


def _field_columns(
    term: nodes.IndexSum,
    block: tuple[nodes.Function, ...],
    axes: dict[nodes.Function, tuple[nodes.Index, ...]],
    factorise: bool,
    coefficients: Mapping[nodes.Function, nodes.AbstractExpression] | None,
) -> nodes.IndexSum | None:
    """Project inside the reduction so signs and constants stay inside the sum."""
    inactive = {f: zero(f.value_shape, (), (), f.scalar_type) for f in axes if f not in block}
    body: nodes.AbstractExpression = term
    if bool(inactive):
        opened: types.OpenAxes = term.opened
        selected = simplify(value_substitution(inactive)(opened.body))
        if isinstance(selected, nodes.Zero):
            return None

        body = index_sum(selected, *opened.axes)

    arguments = tuple(f for f in block if f.domain is not None)
    local = _discretise(types.OpenForm(body, arguments), factorise, coefficients, axes)
    return _quadrature_sum(local.body)


def _grid(
    term: nodes.IndexSum,
    slots: tuple[tuple[nodes.Function, ...], ...],
    axes: dict[nodes.Function, tuple[nodes.Index, ...]],
    sample: Callable[
        [nodes.IndexSum],
        tuple[nodes.AbstractExpression, dict[nodes.AbstractExpression, nodes.AbstractExpression]],
    ],
    has_fields: bool,
    factorise: bool,
    coefficients: Mapping[nodes.Function, nodes.AbstractExpression] | None,
) -> dict[tuple[nodes.Function, ...], nodes.AbstractExpression]:
    """Select field columns before expansion and array columns after sampling."""
    if len(axes) > len(slots):
        # A quadrature grid can cover only part of a mixed form.
        present = set(algorithms.walk(term))
        slots = tuple(tuple(f for f in slot if f in present) for slot in slots)

    shared = None if has_fields else sample(term)
    results = {}
    for block in product(*slots):
        if shared is None:
            expression = _field_columns(term, block, axes, factorise, coefficients)
            if expression is None:
                continue

            sampled, constants = sample(expression)
        else:
            expression = term
            sampled, constants = shared

        columns = {
            f: basis_columns(f, indices) if f in block else zero(f.value_shape, (), (), "real")
            for f, indices in axes.items()
            if f.domain is None
        }
        selected = value_substitution(columns)(sampled) if bool(columns) else sampled
        outputs = tuple(i for f in block for i in axes[f])
        value = _assemble(expression, selected, constants, outputs)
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
