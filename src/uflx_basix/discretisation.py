# SPDX-License-Identifier: MIT
"""Compose real finite element forms with local basis expansions."""

from collections.abc import Container, Mapping

from uflx import algorithms, binding, forms, geometry, nodes, passes, types
from uflx._src.extension import (
    argument_leaves,
    is_point_domain,
    map_argument,
    resolve_reads,
    substitute_fields,
)
from uflx.binding import free_variables, open_scope
from uflx.geometry import Coordinates
from uflx_extensions.reference_geometry import conormal_density

from . import facets, interpolation, spaces
from .basis import _dof_space
from .bindings import _cell_arguments
from .spaces import cell_fields


def on_facet(a: nodes.Operator, sides: tuple[facets._Selection, ...]) -> nodes.Operator:
    """Use the common facet coordinates and realise traces on the oriented parent cells."""
    body = a.opened.body
    if not isinstance(body, nodes.Integral):
        raise ValueError("Expected a facet integral")

    F = body.integration_domain
    if not isinstance(F, nodes.Domain) or not F.parents:
        raise ValueError("Expected a named facet with incident domains")

    facets._check_sides(F, sides)
    edge = facets.interface_coordinates(sides)

    facet = geometry.cell_map(F, 0, edge)
    reads: dict[nodes.AbstractExpression, nodes.AbstractExpression] = {}
    for T, n, (cell, inclusion, area) in zip(
        geometry.trace_operators(F), geometry.normals(F), sides, strict=True
    ):
        if area is None:
            raise ValueError("Expected a physical facet")

        (source,) = T.argument_spaces
        assert isinstance(source, nodes.AbstractSpace)
        g = forms.variable("g", source)
        trace = geometry.pull_back(geometry.pull_back(g, cell), inclusion)
        reads[T] = forms.operator(trace, g)

        normal, _ = conormal_density(geometry.cell_coordinates(cell), area)
        reads[n] = geometry.pull_back(normal, inclusion)

    changed = geometry.change_variables(a, edge)
    changed = binding.replace(changed, facets.measure_substitution(sides))
    result = resolve_reads(changed, lambda f, cell: reads.get(f) if cell == facet else None)
    assert isinstance(result, nodes.Operator)
    return result


def interpolate(
    a: nodes.Operator, targets: Mapping[nodes.Variable, nodes.AbstractSpace]
) -> nodes.Operator:
    """Realise each named interpolation operator on its target reference element."""

    def resolve(
        symbol: nodes.AbstractExpression, cell: nodes.Inclusion
    ) -> nodes.AbstractExpression | None:
        if isinstance(symbol, nodes.Variable) and symbol in targets:
            return interpolation._on_cell(symbol, targets[symbol], cell)

        return None

    result = resolve_reads(a, resolve)
    if any(symbol in targets for symbol in binding.free_variables(result)):
        raise ValueError("Interpolation requires a physical cell read")

    assert isinstance(result, nodes.Operator)
    return result


def reference_fields(
    a: nodes.Operator, reference_spaces: Mapping[nodes.AbstractSpace, nodes.AbstractSpace]
) -> nodes.Operator:
    """Express arguments and matching coefficients in the given reference spaces.

    Change variables first. Keep derivative DOFs in reference coordinates
    unless a physical basis is explicitly composed with this operator.
    """
    body, args = binding.open_scope(a)
    fields: dict[nodes.Variable, tuple[nodes.Variable, types.TransformationLaw]] = {}

    def bind(w: nodes.Variable | nodes.Conjugate) -> nodes.Variable:
        if not isinstance(w, nodes.Variable) or not isinstance(w.domain, nodes.Domain):
            raise ValueError("Expected a physical field argument")

        if w.space not in reference_spaces:
            raise ValueError("Expected a reference space for each argument")

        H = reference_spaces[w.space]
        law = spaces._reference_law(H)
        if (
            H.scalar_type != w.scalar_type
            or geometry.mapped_shape(law, H.value_shape, w.domain) != w.value_shape
        ):
            raise ValueError("Reference element has incompatible physical value type")

        h = forms.variable(("reference", w), H)
        fields[w] = h, law
        return h

    slots = tuple(map_argument(bind, w) for w in args)
    for coefficient in a.free_variables:
        if coefficient.space in reference_spaces:
            bind(coefficient)

    result = substitute_fields(body, fields)
    if any(w in fields for w in binding.free_variables(result)):
        raise ValueError("Unresolved physical field. Change variables before substituting fields.")

    return forms.operator(result, *slots)


def dofs(field: nodes.Variable, *, factorise: bool = False) -> nodes.Variable:
    """Return the array associated with a free finite element field."""
    if field.domain is None:
        raise ValueError("Expected a field")

    return forms.variable(("dofs", field), _dof_space(field.space, factorise))


def _coefficient(
    field: nodes.Variable,
    factorise: bool,
    coefficients: Mapping[nodes.Variable, nodes.AbstractExpression] | None,
) -> nodes.AbstractExpression:
    if coefficients is not None and field in coefficients:
        return coefficients[field]

    return dofs(field, factorise=factorise)


def _check_coefficients(
    a: nodes.Operator,
    factorise: bool,
    coefficients: Mapping[nodes.Variable, nodes.AbstractExpression] | None,
) -> None:
    if coefficients is None:
        return

    if any(f in coefficients for f in a.bound()):
        raise ValueError("Use apply to supply an operator argument")

    for field, data in coefficients.items():
        shape = _dof_space(field.space, factorise).value_shape
        if data.value_shape != shape or data.domain is not None:
            raise ValueError(f"Expected a coefficient array of shape {shape}")


def _has_coefficients(field: nodes.Variable) -> bool:
    """Arrays and fields declared only by their values stay as they are."""
    match field.space:
        case nodes.FunctionSpace():
            return False
        case _:
            return field.domain is not None


def _compose_bases(
    body: nodes.AbstractExpression,
    fields: tuple[nodes.Variable, ...],
    factorise: bool,
    coefficients: Mapping[nodes.Variable, nodes.AbstractExpression] | None,
) -> nodes.AbstractExpression:
    """Bind all field reads, compose with their expansions, then supply the arrays."""
    if not fields:
        return body

    bases = tuple(spaces.basis(f.space, factorise=factorise) for f in fields)
    data = tuple(_coefficient(f, factorise, coefficients) for f in fields)
    local = forms.compose(forms.operator(body, *fields), *bases)
    return local.expand_application(data)


def _reference_read(e: nodes.AbstractExpression) -> nodes.AbstractExpression | None:
    """Check the integration and evaluation domains and select individual cells."""
    domain = e.integration_domain if isinstance(e, nodes.Integral) else e.domain
    if any(isinstance(d, nodes.Domain) for d in argument_leaves(domain)):
        raise ValueError(
            "Expected a reference form. Compose transported fields with their expansions "
            "and lower the form before discretise."
        )

    match e:
        case nodes.PullBack(
            nodes.Variable() as field, nodes.Inclusion(nodes.DisjointUnion(), slot)
        ):
            return spaces._cell_field(field, slot)

        case nodes.Variable(domain=nodes.DisjointUnion()):
            raise ValueError("Select a cell before discretising a field on a disjoint union")

    return None


def _lower_operand(e: nodes.AbstractExpression) -> nodes.AbstractExpression | None:
    """Keep sampling maps and quadrature axes intact while lowering their operands."""
    if e.is_pointwise or isinstance(e, nodes.Integral):
        return None

    if isinstance(e, nodes.PullBack) and isinstance(e.map, nodes.AbstractExpression):
        return None

    return passes.lower(e) if e.domain is not None else e


def _lower_form(
    body: nodes.AbstractExpression,
    factorise: bool,
    coefficients: Mapping[nodes.Variable, nodes.AbstractExpression] | None,
    *,
    sampled: bool,
    bases: Container[nodes.Variable],
) -> nodes.AbstractExpression:
    local = algorithms.top_down(body, _reference_read)

    fields = tuple(f for f in free_variables(local) if f not in bases and _has_coefficients(f))
    reference = _compose_bases(local, fields, factorise, coefficients)

    # Basis substitution exposes reference derivatives and tensor contractions.
    if sampled:
        return algorithms.top_down(reference, _lower_operand)

    return passes.lower(reference)


def _arrays(arguments, factorise: bool):
    """Keep the mixed argument groups on each cell in declaration order."""

    def array(field: nodes.Variable | nodes.Conjugate) -> nodes.Variable:
        if not isinstance(field, nodes.Variable):
            raise ValueError("Expected real variable arguments")

        return dofs(field, factorise=factorise) if _has_coefficients(field) else field

    return map_argument(array, arguments)


def discretise(
    a: nodes.Operator,
    *,
    factorise: bool = False,
    coefficients: Mapping[nodes.Variable, nodes.AbstractExpression] | None = None,
) -> nodes.Operator:
    """Compose a reference form with the bases of its fields.

    First compose transported arguments with their expansions, then pull
    back the integral with passes.lower or optimisation.lower_optimised.

    The open body treats arguments and free fields alike. Compose their
    bases, supply coefficient arrays, then bind only the original slots.

    Each expanded argument becomes an array of local coefficients. Mixed
    slots stay together on each cell. Free fields with expansions, including
    coordinates, become dofs(field) unless overridden by coefficients.
    Arrays and fields declared only by their values keep their original
    spaces. Use spaces.cell_fields for individual cell arrays.

    The result is a lowered reference form ready for optimisation and
    quadrature. With factorise=True, expose the axes of native tensor
    products. Use forms.compose directly to choose other bases.
    """
    _check_coefficients(a, factorise, coefficients)
    body, arguments = open_scope(a)
    sampled = not isinstance(body, nodes.Integral) and any(
        _point_map(e) is not None for e in algorithms.walk(body)
    )
    local = _lower_form(body, factorise, coefficients, sampled=sampled, bases=())
    slots = _arrays(_cell_arguments(arguments, cell_fields), factorise)
    return forms.operator(local, *slots)


def _point_map(e: nodes.AbstractExpression) -> Coordinates | None:
    match e:
        case nodes.PullBack(_, mapping=Coordinates(source) as mapping) if is_point_domain(source):
            return mapping
        case _:
            return None
