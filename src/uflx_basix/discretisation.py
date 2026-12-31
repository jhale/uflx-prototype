# SPDX-License-Identifier: MIT
"""Compose real finite element forms with local basis expansions."""

from collections.abc import Container, Mapping

from uflx import algorithms, nodes, passes, types
from uflx._src.extension import is_point_domain, map_argument
from uflx.binding import free_functions, open_scope, value_substitution
from uflx.forms import form, function

from . import spaces
from .basis import _basis_data, _dof_space
from .bindings import _cell_arguments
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
    bases: Container[nodes.Function],
) -> nodes.AbstractExpression:
    """Apply each field's basis to its local arrays, leaving parameters alone."""
    replacements = {}
    for field in free_functions(body):
        if field.domain is None or field in bases or _basis_data(field) is not None:
            continue

        domain = field.domain
        topology = domain.source if isinstance(domain, nodes.ParametrisedDomain) else domain
        if isinstance(topology, nodes.DisjointUnion):
            # A field on a union has no single local basis. Its restrictions
            # become individual fields once geometry lowering selects a cell.
            continue

        data = _coefficient(field, factorise, coefficients)
        B = spaces.basis(field.space, factorise=factorise)
        replacements[field] = B.expand_application((data,))

    return value_substitution(replacements)(body)


def _select_cell(e: nodes.AbstractExpression) -> nodes.Function | None:
    match e:
        case nodes.PullBack(value, nodes.Inclusion(nodes.DisjointUnion(), slot)):
            if isinstance(value, nodes.ReferenceValue) and value.coefficient_space is not None:
                value = value.expression

            if isinstance(value, nodes.Function):
                return spaces._cell_field(value, slot)

        case nodes.Function(
            domain=nodes.DisjointUnion() | nodes.ParametrisedDomain(source=nodes.DisjointUnion())
        ):
            raise ValueError("Select a cell before discretising a field on a disjoint union")

    return None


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
    bases: Container[nodes.Function],
) -> nodes.AbstractExpression:
    # Hold physical DOFs fixed when differentiating. A sampled form already
    # lives on the reference cell and must keep its quadrature axes.
    local = _expand_fields(body, factorise, coefficients, bases)
    if not sampled:
        physical = passes.apply_derivatives(local)
        local = passes.expand_pull_backs(passes.expand_integrals(physical))

    # Both the pull-back and the basis itself (e.g. Hermite vertex gradients)
    # can introduce coordinate fields that were absent from the original form.
    local = algorithms.top_down(local, _select_cell)
    reference = _expand_fields(local, factorise, coefficients, bases)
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
    local = _lower_form(body, factorise, coefficients, sampled=sampled, bases=())
    return form(local, *slots)


def _point_map(e: nodes.AbstractExpression) -> nodes.DomainMap | None:
    match e:
        case nodes.PullBack(_, nodes.DomainMap(source) as mapping) if is_point_domain(source):
            return mapping
        case _:
            return None
