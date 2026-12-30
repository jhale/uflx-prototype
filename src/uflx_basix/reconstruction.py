# SPDX-License-Identifier: MIT
"""Represent continuous fields on a parametrised Basix cell or facet."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import cache, partial
from typing import overload

from uflx import algorithms, nodes, types
from uflx._src.extension import (
    argument_leaves,
    entry_function,
    facet_symbols,
    local_combination,
    map_argument,
)
from uflx.binding import occurs_in_values, open_scope
from uflx.calculus import curl, gradient
from uflx.forms import form, function, mapped_space, tensor_product
from uflx.geometry import (
    ambient_dimension,
    composition,
    contravariant_piola,
    covariant_piola,
    intrinsic_dimension,
    normals,
    piola_scale,
    transform_components,
)
from uflx.geometry import pull_back as pull_back_field
from uflx.passes import apply_gradients, expand_applications
from uflx.tensors import transpose
from uflx_extensions.reference_geometry import (
    conormal_density,
    div_flux,
    flux,
    grad,
    integrate,
)

from ._layout import split_value
from .bindings import Bindings
from .cells import BasixCell
from .facets import facet_trace, reference_facet_area_vector, subentity_inclusion
from .interpolation import Interpolate, _interpolate_cell
from .spaces import BasixSpace, element_and_value


@dataclass(frozen=True, slots=True)
class Side:
    """One parent chart of an oriented reference facet."""

    x: nodes.Function
    number: int | nodes.AbstractExpression
    orientation: int | nodes.AbstractExpression


def _reference_space(space: nodes.MappedSpace, cell: BasixCell) -> nodes.AbstractSpace:
    """Realise each source factor on its corresponding reference cell."""

    factors, values = split_value(space.reference_space)
    cells = cell.factors if len(factors) > 1 else (cell,)
    if not factors or len(factors) != len(cells):
        raise ValueError("Expected one basis per reference cell factor")

    bases = []
    for basis, K in zip(factors, cells, strict=True):
        if not isinstance(basis, BasixSpace):
            raise ValueError("Expected a Basix space on a named domain")

        bases.append(BasixSpace(K, basis.element_data, basis.scalar_type))

    reference = bases[0]
    if len(bases) > 1:
        product = tensor_product(bases[0], bases[1], *bases[2:])
        reference = mapped_space(product, cell, composition)

    return reference if values is None else tensor_product(reference, values)


def reference_field(
    field: nodes.Function, cell: BasixCell, *, side: int | None = None
) -> nodes.Function:
    """Identify a physical field's coefficients on the selected reference cell."""
    region = field.domain
    if not isinstance(region, nodes.Domain):
        raise ValueError("Expected a field on a named domain")

    space = field.space
    if not isinstance(space, nodes.MappedSpace):
        raise ValueError("Expected a Basix space on a named domain")

    reference = _reference_space(space, cell)
    source = space.reference_space.domain
    assert source is not None
    label = ("reference", region, source, space.law, field.label)

    if side is not None:
        label = (*label, side)

    return function(reference, label)


def _interpolant(
    field: nodes.AbstractExpression, space: nodes.AbstractSpace, x: nodes.AbstractExpression
) -> nodes.AbstractExpression:
    """Interpolate reference components, then map the interpolant back to physical values."""
    if not isinstance(space, nodes.MappedSpace) or not isinstance(x.domain, BasixCell):
        raise ValueError("Expected a Basix interpolation target")

    V, _ = element_and_value(_reference_space(space, x.domain))
    if V is None:
        raise ValueError("Interpolation requires one Basix element")

    if V.elements[0].interpolation_nderivs:
        raise NotImplementedError("interpolation with derivative DOFs is not supported")

    J = gradient(x)
    result = _interpolate_cell(field, V, J, space.law)
    return transform_components(result, space.law, J)


def _cell(x: nodes.Function, region: nodes.Domain) -> BasixCell:
    cell = x.domain
    if not isinstance(cell, BasixCell) or x.scalar_type != "real" or x.argument_spaces:
        raise ValueError("Expected real coordinates on a Basix cell")

    if intrinsic_dimension(region) != cell.dimension or x.value_shape != (
        ambient_dimension(region),
    ):
        raise ValueError("Coordinate dimensions do not match the domain")

    return cell


def _bind(
    field: nodes.Function | nodes.Conjugate,
    *,
    region: nodes.Domain,
    cell: BasixCell,
    fields: Mapping[nodes.Function, nodes.Function] | None = None,
    side: int | None = None,
    sources: dict[nodes.Function, nodes.Function] | None = None,
) -> nodes.Function:
    if not isinstance(field, nodes.Function):
        raise ValueError("Expected a real field argument")

    if field.domain != region:
        raise ValueError("Field belongs to another domain")

    if fields is None:
        reference = reference_field(field, cell, side=side)
        if sources is not None:
            sources[reference] = field

        return reference

    if field not in fields:
        raise ValueError(f"Missing reference field for {field.label!r}")

    if not isinstance(field.space, nodes.MappedSpace):
        raise ValueError("Expected a mapped field")

    reference = fields[field]
    expected = _reference_space(field.space, cell)
    if not isinstance(reference, nodes.Function) or reference.space != expected:
        raise ValueError(f"Wrong reference space for {field.label!r}")

    return reference


def _reconstruct(
    body: nodes.AbstractExpression,
    region: nodes.Domain,
    x: nodes.AbstractExpression,
    bind: Callable[[nodes.Function], nodes.Function],
    *,
    density: nodes.AbstractExpression | None = None,
    incidence: Callable[[nodes.AbstractExpression], nodes.AbstractExpression | None] | None = None,
) -> nodes.AbstractExpression:
    """Express fields and differential operators in the coordinates of one domain."""

    @cache
    def local_field(
        value: nodes.AbstractExpression,
    ) -> tuple[nodes.AbstractExpression, types.TransformationLaw] | None:
        if value.domain != region:
            return None

        if isinstance(value, nodes.Function) and isinstance(value.space, nodes.MappedSpace):
            return bind(value), value.space.law

        return local_combination(value, local_field, lambda s: algorithms.top_down(s, reconstruct))

    def piola_source(
        value: nodes.AbstractExpression, law: types.TransformationLaw
    ) -> nodes.AbstractExpression | None:
        local = local_field(value)
        return local[0] if local is not None and local[1] == law else None

    def reconstruct(node: nodes.AbstractExpression) -> nodes.AbstractExpression | None:
        if incidence is not None:
            value = incidence(node)
            if value is not None:
                return value

        match node:
            case Interpolate(expression=f, space=space) if space.domain == region:
                return _interpolant(algorithms.top_down(f, reconstruct), space, x)
            case nodes.Function(space=nodes.MappedSpace(law=law), domain=nodes.Domain()):
                return transform_components(bind(node), law, gradient(x))
            case nodes.Function(domain=nodes.Domain()):
                raise ValueError("Expected a Basix space on a named domain")
            case nodes.Coordinate():
                if node.domain != region:
                    raise ValueError("Coordinate belongs to another domain")

                return x
            case nodes.Divergence(f):
                source = piola_source(f, contravariant_piola)
                if source is not None:
                    return div_flux(source, x)

                return algorithms.top_down(node.expand_in_gradients(), reconstruct)
            case nodes.Curl(f):
                source = piola_source(f, covariant_piola)
                if source is None:
                    if intrinsic_dimension(region) < ambient_dimension(region):
                        # Antisymmetry cancels the mixed derivatives of the chart.
                        field = algorithms.top_down(f, reconstruct)
                        J = gradient(x)
                        A = transpose(J) @ gradient(field, J.domain)
                        return (A[1, 0] - A[0, 1]) / piola_scale(J)

                    return algorithms.top_down(node.expand_in_gradients(), reconstruct)

                if intrinsic_dimension(region) == 2:
                    return curl(source) / piola_scale(gradient(x))

                return flux(curl(source), x)
            case nodes.Gradient(f):
                return grad(algorithms.top_down(f, reconstruct), x)
            case nodes.Integral(f, domain):
                if domain != region:
                    raise ValueError("Integral belongs to another domain")

                return integrate(algorithms.top_down(f, reconstruct), x, density=density)
            case _:
                return None

    return algorithms.top_down(body, reconstruct)


def _restrict(value: nodes.AbstractExpression, side: Side) -> nodes.AbstractExpression:
    if value.domain is None:
        return value

    return facet_trace(
        apply_gradients(value), local_facet=side.number, permutation=side.orientation
    )


def _slots(
    arguments: tuple[types.Argument[nodes.Function | nodes.Conjugate], ...],
) -> tuple[tuple[nodes.Function, ...], ...]:
    """Flatten the leaves of each slot in declaration order."""
    return tuple(tuple(map(entry_function, argument_leaves(s))) for s in arguments)


def _facet_arguments(arguments, facet, bindings, intrinsic):
    """Duplicate a mixed slot only on sides incident to its own domain."""

    def local_argument(arg):
        domains = {field.domain for field in argument_leaves(arg)}
        if len(domains) > 1:
            return tuple(local_argument(member) for member in arg)

        (domain,) = domains
        if domain == facet:
            return map_argument(intrinsic, arg)

        fields = tuple(
            map_argument(bind, arg)
            for parent, bind in zip(facet.parents, bindings, strict=True)
            if parent == domain
        )
        if not fields:
            raise ValueError("Field belongs to another domain")

        return fields[0] if len(fields) == 1 else fields

    return tuple(local_argument(arg) for arg in arguments)


def _facet_form(
    opened: types.OpenForm,
    facet: nodes.Domain,
    sides: tuple[Side, ...],
    sources: dict[nodes.Function, nodes.Function] | None,
) -> types.OpenForm:
    operators = {op: i for i, op in enumerate(facet_symbols(facet))}
    if len(sides) != len(facet.parents):
        raise ValueError("Expected one coordinate chart per facet side")

    cells = tuple(_cell(s.x, parent) for s, parent in zip(sides, facet.parents, strict=True))
    charts = tuple(
        subentity_inclusion(
            K, dimension=facet.dimension, local_entity=s.number, permutation=s.orientation
        )
        for K, s in zip(cells, sides, strict=True)
    )
    reference = charts[0].source
    if not isinstance(reference, BasixCell) or any(chart.source != reference for chart in charts):
        raise ValueError("All sides must share a reference facet")

    bindings = tuple(
        cache(partial(_bind, region=parent, cell=K, side=i, sources=sources))
        for i, (parent, K) in enumerate(zip(facet.parents, cells, strict=True))
    )
    intrinsic = cache(partial(_bind, region=facet, cell=reference, sources=sources))

    slots = _facet_arguments(opened.arguments, facet, bindings, intrinsic)

    x = pull_back_field(sides[0].x, charts[0])

    # Reuse the first chart's area factor when its conormal is already needed.
    normal_values = {}
    density = None
    for i, n in enumerate(normals(facet)):
        if not occurs_in_values(n, opened.body):
            continue

        area = reference_facet_area_vector(cells[i], sides[i].number)
        direction, scale = conormal_density(sides[i].x, area)
        normal_values[n] = pull_back_field(direction, charts[i])
        if i == 0:
            density = pull_back_field(scale, charts[i])

    def incidence(node):
        """Resolve side symbols while changing the domain of enclosing derivatives."""
        match node:
            case nodes.Partial(nodes.Function() as op, (nodes.AbstractExpression() as field,)) if (
                op in operators
            ):
                i = operators[op]
                value = _reconstruct(field, facet.parents[i], sides[i].x, bindings[i])
                return value if value.domain is None else pull_back_field(value, charts[i])
            case nodes.Function():
                return normal_values.get(node)
            case _:
                return None

    # Keep the compositions until differentiation has applied the chain rule.
    selections = dict(zip(charts, sides, strict=True))

    def sample(node):
        if isinstance(node, nodes.PullBack) and node.map in selections:
            return _restrict(node.expression, selections[node.map])

        return None

    body = _reconstruct(opened.body, facet, x, intrinsic, density=density, incidence=incidence)
    return types.OpenForm(algorithms.top_down(apply_gradients(body), sample), slots)


@overload
def pull_back(
    a: nodes.Form, x: nodes.Function | tuple[Side, ...], *, bindings: Bindings | None = None
) -> nodes.Form: ...


@overload
def pull_back(
    a: nodes.AbstractExpression,
    x: nodes.Function,
    fields: Mapping[nodes.Function, nodes.Function],
) -> nodes.AbstractExpression: ...


def pull_back(
    a: nodes.AbstractExpression,
    x: nodes.Function | tuple[Side, ...],
    fields: Mapping[nodes.Function, nodes.Function] | None = None,
    *,
    bindings: Bindings | None = None,
) -> nodes.AbstractExpression:
    """Express a form or a field expression in reference coordinates.

    For an expression, pass the reference functions explicitly, for example
    ``pull_back(divergence(q), x, {q: q_hat})``. The physical space supplies
    the transformation law. The result is free in x and q_hat. Parameters
    with no spatial domain need no binding. The chart x parameterises the named domain.

    Forms determine their reference slots from their argument declarations.
    Pass bindings to retain the physical source of each reference field.
    For a facet integral, supply the parent sides in trace component order.
    Parent arguments acquire one copy per matching incidence. Fields defined
    on the facet itself use the first chart and a single set of coefficients.
    """
    if isinstance(a, nodes.Form):
        if fields is not None:
            raise TypeError("A form binds its own reference fields")

        body, arguments = open_scope(a)
    else:
        if fields is None or isinstance(x, tuple):
            raise TypeError("An expression requires a cell chart and explicit reference fields")

        body, arguments = a, ()

    body = expand_applications(body)
    region = body.integration_domain if isinstance(body, nodes.Integral) else body.domain
    if not isinstance(region, nodes.Domain):
        raise ValueError("Expected a single physical domain")

    sources = {} if bindings is not None else None
    if isinstance(x, tuple):
        if not region.parents:
            raise ValueError("Expected a facet domain")

        expression, slots = _facet_form(types.OpenForm(body, arguments), region, x, sources)
    else:
        if region.parents:
            raise ValueError("Expected coordinate charts for the facet sides")

        cell = _cell(x, region)
        bind = cache(partial(_bind, region=region, cell=cell, fields=fields, sources=sources))
        expression = _reconstruct(body, region, x, bind)
        if fields is not None:
            return expression

        slots = tuple(map_argument(bind, arg) for arg in arguments)

    if bindings is not None:
        assert isinstance(a, nodes.Form) and sources is not None
        # A fresh opening keeps substitution hygienic. Relate its slots to
        # the public opening, including a copy for each incident side.
        original = dict(
            zip(map(entry_function, argument_leaves(arguments)), a.bound(), strict=True)
        )
        bindings.slots = tuple(
            tuple(original[sources.pop(ref)] for ref in slot) for slot in _slots(slots)
        )
        bindings.fields.update(sources)

    return form(expression, *slots)
