# SPDX-License-Identifier: MIT
"""Represent continuous fields on a parametrised Basix cell or facet."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache, partial

from uflx import algorithms, nodes, types
from uflx._src.extension import argument_leaves, facet_symbols, map_argument
from uflx.binding import open_scope
from uflx.calculus import curl, gradient, integral
from uflx.forms import form, function, tensor_product
from uflx.geometry import normals
from uflx.geometry import pull_back as compose
from uflx.passes import apply_gradients, expand_applications
from uflx.tensors import inverse, transpose
from uflx_extensions.reference_geometry import (
    conormal_density,
    div_flux,
    flux,
    grad,
    integrate,
    piola_scale,
)

from .cells import BasixCell
from .facets import facet_trace, reference_facet_area_vector, subentity_inclusion
from .spaces import BasixSpace, element_and_value


@dataclass(frozen=True, slots=True)
class Side:
    """One parent chart of an oriented reference facet."""

    x: nodes.Function
    number: int | nodes.AbstractExpression
    orientation: int | nodes.AbstractExpression


def reference_field(
    field: nodes.Function, cell: BasixCell, *, side: int | None = None
) -> nodes.Function:
    """Identify a physical field's coefficients on the selected reference cell."""
    basis, values = element_and_value(field.space)
    if basis is None or not isinstance(basis.domain, nodes.Domain):
        raise ValueError("Expected a Basix space on a named domain")

    reference = BasixSpace(cell, basis.element_data, basis.scalar_type)
    label = ("reference", basis.domain.label, basis.domain.geometric_dimension, field.label)
    if side is not None:
        label = (*label, side)

    if values is not None:
        return function(tensor_product(reference, values), label)

    return function(reference, label)


def _physical(field: nodes.Function, x: nodes.AbstractExpression) -> nodes.AbstractExpression:
    """Expand the Basix map in reference coordinates."""
    if not isinstance(field.space, BasixSpace):
        # Scalar basis with independent components.
        return field

    match field.space.law:
        case ((), 0):
            return field
        case ((), 1):
            return field / piola_scale(gradient(x))
        case (("contravariant",), 1):
            return flux(field, x)
        case (("covariant",), 0):
            return field @ inverse(gradient(x))
        case (("covariant", "covariant"), 0):
            K = inverse(gradient(x))
            return transpose(K) @ field @ K
        case (("contravariant", "contravariant"), 2):
            J = gradient(x)
            scale = piola_scale(J)
            return (J @ field @ transpose(J)) / (scale * scale)
        case _:
            raise ValueError("Unsupported element transformation")


def _cell(x: nodes.Function, region: nodes.Domain) -> BasixCell:
    cell = x.domain
    if not isinstance(cell, BasixCell) or x.scalar_type != "real" or x.argument_spaces:
        raise ValueError("Expected real coordinates on a Basix cell")

    if region.dimension != cell.dimension or x.value_shape != (region.geometric_dimension,):
        raise ValueError("Coordinate dimensions do not match the domain")

    return cell


def _bind(
    field: nodes.Function | nodes.Conjugate,
    *,
    region: nodes.Domain,
    cell: BasixCell,
    side: int | None = None,
) -> nodes.Function:
    if not isinstance(field, nodes.Function):
        raise ValueError("Expected a real field argument")

    if field.domain != region:
        raise ValueError("Field belongs to another domain")

    return reference_field(field, cell, side=side)


def _cell_expression(
    body: nodes.AbstractExpression,
    region: nodes.Domain,
    x: nodes.AbstractExpression,
    bind: Callable[[nodes.Function], nodes.Function],
) -> nodes.AbstractExpression:
    """Transform the parent expression before any restriction to its facet."""

    def piola_source(
        value: nodes.AbstractExpression, law: types.TransformationLaw
    ) -> nodes.AbstractExpression | None:
        # Scalar multiplication commutes with either vector Piola map.
        scale = None
        if isinstance(value, nodes.Product):
            a, b = value.first, value.second
            scale, value = (a, b) if a.value_shape == () else (b, a)

        match value:
            case nodes.Function(domain=nodes.Domain()):
                q = bind(value)
            case _:
                return None

        if not isinstance(q.space, BasixSpace) or q.space.law != law:
            return None

        if scale is None:
            return q

        return algorithms.top_down(scale, reconstruct) * q

    def reconstruct(node: nodes.AbstractExpression) -> nodes.AbstractExpression | None:
        match node:
            case nodes.Function(domain=nodes.Domain()):
                return _physical(bind(node), x)
            case nodes.Coordinate():
                if node.domain != region:
                    raise ValueError("Coordinate belongs to another domain")

                return x
            case nodes.Divergence(f):
                source = piola_source(f, (("contravariant",), 1))
                if source is not None:
                    return div_flux(source, x)

                return algorithms.top_down(node.expand_in_gradients(), reconstruct)
            case nodes.Curl(f):
                source = piola_source(f, (("covariant",), 0))
                if source is None:
                    return algorithms.top_down(node.expand_in_gradients(), reconstruct)

                if region.dimension == 2:
                    return curl(source) / piola_scale(gradient(x))

                return flux(curl(source), x)
            case nodes.Gradient(f):
                return grad(algorithms.top_down(f, reconstruct), x)
            case nodes.Integral(f, domain):
                if domain != region:
                    raise ValueError("Integral belongs to another domain")

                return integrate(algorithms.top_down(f, reconstruct), x)
            case _:
                return None

    return algorithms.top_down(body, reconstruct)


def _restrict(value: nodes.AbstractExpression, side: Side) -> nodes.AbstractExpression:
    if value.domain is None:
        return value

    return facet_trace(
        apply_gradients(value), local_facet=side.number, permutation=side.orientation
    )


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
) -> nodes.Form:
    operators = {op: i for i, op in enumerate(facet_symbols(facet))}
    normal_fields = {n: i for i, n in enumerate(normals(facet))}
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
        cache(partial(_bind, region=parent, cell=K, side=i))
        for i, (parent, K) in enumerate(zip(facet.parents, cells, strict=True))
    )
    intrinsic = cache(partial(_bind, region=facet, cell=reference))

    slots = _facet_arguments(opened.arguments, facet, bindings, intrinsic)

    x = compose(sides[0].x, charts[0])

    @cache
    def geometry(i: int):
        side = sides[i]
        area = reference_facet_area_vector(cells[i], side.number)
        return conormal_density(side.x, area)

    def reconstruct(node: nodes.AbstractExpression) -> nodes.AbstractExpression | None:
        match node:
            case nodes.Partial(op, (nodes.AbstractExpression() as field,)) if op in operators:
                i = operators[op]
                value = _cell_expression(field, facet.parents[i], sides[i].x, bindings[i])
                return value if value.domain is None else compose(value, charts[i])
            case nodes.Function() if node in normal_fields:
                i = normal_fields[node]
                return compose(geometry(i)[0], charts[i])
            case nodes.Coordinate(domain=domain) if domain == facet:
                return x
            case nodes.Function(domain=domain) if domain == facet:
                return _physical(intrinsic(node), x)
            case nodes.Gradient(f):
                return grad(algorithms.top_down(f, reconstruct), x)
            case nodes.Divergence() | nodes.Curl():
                return algorithms.top_down(node.expand_in_gradients(), reconstruct)
            case nodes.Integral(f, domain):
                if domain != facet:
                    raise ValueError("Integral belongs to another facet")

                # Both charts describe the same measure. Count it only once.
                ds = compose(geometry(0)[1], charts[0])
                return integral(algorithms.top_down(f, reconstruct) * ds, reference)
            case nodes.Function(domain=nodes.Domain()):
                raise ValueError("Unrecognised facet field or missing trace")
            case _:
                return None

    # Keep the compositions until differentiation has applied the chain rule.
    selections = dict(zip(charts, sides, strict=True))

    def sample(node):
        if isinstance(node, nodes.PullBack) and node.map in selections:
            return _restrict(node.expression, selections[node.map])

        return None

    body = algorithms.top_down(opened.body, reconstruct)
    return form(algorithms.top_down(apply_gradients(body), sample), *slots)


def pull_back(
    a: nodes.Form,
    x: nodes.Function | tuple[Side, ...],
) -> nodes.Form:
    """Express a finite element form in the coordinates of a cell or its facet.

    For a facet integral, supply the parent sides in trace component order.
    Parent arguments acquire one copy per matching incidence. Fields defined
    on the facet itself use the first chart and a single set of coefficients.
    """
    body, arguments = open_scope(a)
    body = expand_applications(body)
    region = body.integration_domain if isinstance(body, nodes.Integral) else body.domain
    if not isinstance(region, nodes.Domain):
        raise ValueError("Expected a single named domain")

    if isinstance(x, tuple):
        return _facet_form(types.OpenForm(body, arguments), region, x)

    if region.parents != ():
        raise ValueError("Expected coordinate charts for the facet sides")

    bind = cache(partial(_bind, region=region, cell=_cell(x, region)))
    slots = tuple(map_argument(bind, arg) for arg in arguments)
    return form(_cell_expression(body, region, x, bind), *slots)
