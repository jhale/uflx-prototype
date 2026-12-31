# SPDX-License-Identifier: MIT
"""Discretise and tabulate real finite element forms.

Use discretise on a physical or reference form. Use tabulate_form to keep
mixed argument slots or tabulate to return tensor blocks directly.
"""

from collections.abc import Callable, Iterator, Mapping
from itertools import product

import numpy as np
from numpy.typing import NDArray

from uflx import algorithms, calculus, nodes, passes, tensors, types
from uflx._src.extension import (
    allowed_in_core_normal_form,
    argument_leaves,
    array_blocks,
    explicit_form,
    is_point_domain,
    is_statically_empty_sum,
    map_argument,
    map_values,
    multilinear_body,
)
from uflx.arithmetic import zero
from uflx.binding import free_functions, open_scope, value_substitution
from uflx.forms import form, function, value_space
from uflx.optimisation import group_reductions
from uflx_extensions import literals

from . import spaces
from ._sampling import ProductEvaluation, TableSource, factor_tables, sample_products, sample_sum
from .basis import _dof_space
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


def _coefficient(
    field: nodes.Function,
    factorise: bool,
    coefficients: Mapping[nodes.Function, nodes.AbstractExpression] | None,
) -> nodes.AbstractExpression:
    if coefficients is not None and field in coefficients:
        return coefficients[field]

    return dofs(field, factorise=factorise)


def _check_coefficients(
    a: nodes.Form,
    factorise: bool,
    coefficients: Mapping[nodes.Function, nodes.AbstractExpression] | None,
) -> None:
    if coefficients is None:
        return

    if any(f in coefficients for f in a.bound()):
        raise ValueError("Use partial to supply a form argument")

    for field, data in coefficients.items():
        shape = _dof_space(field.space, factorise).value_shape
        if data.value_shape != shape or data.domain is not None:
            raise ValueError(f"Expected a coefficient array of shape {shape}")


def _expand_fields(
    body: nodes.AbstractExpression,
    factorise: bool,
    coefficients: Mapping[nodes.Function, nodes.AbstractExpression] | None,
) -> nodes.AbstractExpression:
    """Apply each field's basis to its local arrays, leaving parameters alone."""
    replacements = {}
    for field in free_functions(body):
        if field.domain is None:
            continue

        data = tuple(_coefficient(f, factorise, coefficients) for f in cell_fields(field))
        argument = data[0] if len(data) == 1 else data
        B = spaces.basis(field.space, factorise=factorise)
        replacements[field] = B.expand_application((argument,))

    return value_substitution(replacements)(body)


def _lower_operand(e: nodes.AbstractExpression) -> nodes.AbstractExpression | None:
    """Keep sampling maps and quadrature axes intact while lowering their operands."""
    if e.is_pointwise or isinstance(e, nodes.Integral):
        return None

    if isinstance(e, nodes.PullBack) and isinstance(e.map, nodes.DomainMap):
        return None

    return passes.lower(e) if e.domain is not None else e


def _lower_form(
    body: nodes.AbstractExpression,
    factorise: bool,
    coefficients: Mapping[nodes.Function, nodes.AbstractExpression] | None,
    *,
    sampled: bool,
) -> nodes.AbstractExpression:
    # Hold physical DOFs fixed when differentiating. A sampled form already
    # lives on the reference cell and must keep its quadrature axes.
    local = _expand_fields(body, factorise, coefficients)
    if not sampled:
        physical = passes.apply_derivatives(local)
        local = passes.expand_pull_backs(passes.expand_integrals(physical))

    # Both the pull-back and the basis itself (e.g. Hermite vertex gradients)
    # can introduce coordinate fields that were absent from the original form.
    reference = _expand_fields(local, factorise, coefficients)
    return algorithms.top_down(reference, _lower_operand) if sampled else passes.lower(reference)


def _arrays(arguments, factorise: bool):
    """Keep the mixed argument groups on each cell in declaration order."""

    def array(field: nodes.Function | nodes.Conjugate) -> nodes.Function:
        if not isinstance(field, nodes.Function):
            raise ValueError("Expected real function arguments")

        return dofs(field, factorise=factorise) if field.domain is not None else field

    return map_argument(array, arguments)


def discretise(
    a: nodes.Form,
    *,
    factorise: bool = False,
    coefficients: Mapping[nodes.Function, nodes.AbstractExpression] | None = None,
) -> nodes.Form:
    """Compose a physical or reference form with the bases of its fields.

    Each argument becomes an array of local coefficients. Mixed slots stay
    together on each cell. Free fields, including coordinates, become
    dofs(field) unless overridden by coefficients. Domain-independent
    parameters stay free. Use spaces.cell_fields for individual cell arrays.

    The result is a lowered reference form ready for optimisation and
    quadrature. With factorise=True, expose the axes of native tensor
    products. Use compose directly to choose other bases.
    """
    _check_coefficients(a, factorise, coefficients)
    body, arguments = open_scope(a)
    slots = _arrays(_cell_arguments(arguments, cell_fields), factorise)
    sampled = not isinstance(body, nodes.Integral) and any(
        _point_map(e) is not None for e in algorithms.walk(body)
    )
    local = _lower_form(body, factorise, coefficients, sampled=sampled)
    return form(local, *slots)


def _point_map(e: nodes.AbstractExpression) -> nodes.DomainMap | None:
    match e:
        case nodes.PullBack(_, nodes.DomainMap(source) as mapping) if is_point_domain(source):
            return mapping
        case _:
            return None


def _point_maps(body: nodes.AbstractExpression) -> Iterator[nodes.DomainMap]:
    for node in algorithms.walk(body):
        if not isinstance(node, nodes.PullBack) or (mapping := _point_map(node)) is None:
            continue

        # Check the integrand, excluding the sampling maps of nested measures.
        if any(
            not allowed_in_core_normal_form(e) and _point_map(e) is None
            for e in algorithms.walk(node.expression)
        ):
            raise ValueError("Expected a reference integrand in core normal form")

        yield mapping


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
    _check_coefficients(a, factorise, coefficients)
    body, arguments = open_scope(a)

    # Sampling the open body treats all arguments as coefficients. There is
    # just one scalar or tensor value per grid, independent of the slot sizes.
    values, tables = tabulate(
        form(body), factorise=factorise, coefficients=coefficients, cellwise=cellwise
    )

    slots = _arrays(_cell_arguments(arguments, cell_fields), factorise)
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
    Sample each grid once. Extract array blocks inside the quadrature
    sum so that different grids contribute separately to each block.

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

    _check_coefficients(a, factorise, coefficients)
    body = multilinear_body(a)
    arguments = _cell_arguments(a.opened.arguments, cell_fields)
    slots = tuple(map(argument_leaves, arguments))
    arrays = _arrays(slots, factorise)

    blocks = {
        key: zero(tuple(n for f in fields for n in f.value_shape) + a.value_shape, (), (), "real")
        for key, fields in zip(product(*slots), product(*arrays), strict=True)
    }
    if isinstance(body, nodes.Zero):
        return blocks, Tables({}, {})

    terms = group_reductions(body)
    has_fields = any(f.domain is not None for f in (*a.bound(), *a.free_functions))
    if any(is_statically_empty_sum(term) for term in terms):
        raise ValueError("Expected nonempty quadrature arrays")

    if cellwise is None:
        cellwise = _orientations(a, factorise, coefficients) if has_fields else ()

    reserved = set(a.free_functions)
    if coefficients is not None:
        for data in coefficients.values():
            reserved.update(free_functions(data))

    tables: dict[nodes.Function, literals.ArrayLiteral] = {}
    sources: dict[nodes.Function, TableSource] = {}
    bind = _table_binder(tables, reserved)
    inputs: dict[nodes.Function, nodes.AbstractExpression] = {}
    if factorise and transform is not None:
        inputs = {
            field: _coefficient(field, factorise, coefficients)
            for field in a.free_functions
            if field.domain is not None
        }

    for term in terms:
        factor = None
        if has_fields:
            points = set(_point_maps(term))
            if bool(inputs) and transform is not None and len(points) == 1:
                (point,) = points
                factor = factor_tables(term)
                term = sample_products(term, point, inputs, transform, factor)

            term = _lower_form(term, factorise, coefficients, sampled=True)
            assert isinstance(term, nodes.IndexSum)

        sampled, constants = sample_sum(term, cellwise, factor, bind, sources)
        entries = array_blocks(sampled, arrays)
        for key, entry in zip(blocks, entries.values(), strict=True):
            if isinstance(entry, nodes.Zero):
                continue

            if constants:
                entry = value_substitution(constants)(entry)

            value = map_values(term, lambda _: entry)
            previous = blocks[key]
            blocks[key] = value if isinstance(previous, nodes.Zero) else previous + value

    return blocks, Tables(tables, sources)
