# SPDX-License-Identifier: MIT
"""Represent continuous fields on a parametrised Basix cell or facet."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache, partial

from uflx import algorithms, nodes, types
from uflx._src.extension import map_argument
from uflx.binding import open_scope
from uflx.calculus import curl, gradient, integral
from uflx.forms import form, function, tensor_product
from uflx.passes import expand_applications
from uflx.tensors import inverse, tensor, transpose
from uflx_extensions.reference_geometry import (
    conormal_density,
    div_flux,
    flux,
    grad,
    integrate,
    piola_scale,
)

from ._entities import entity_vertices, selection
from .cells import BasixCell
from .facets import facet_trace, reference_facet_area_vector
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


def _physical(field: nodes.Function, x: nodes.Function) -> nodes.AbstractExpression:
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
    x: nodes.Function,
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
    return facet_trace(value, local_facet=side.number, permutation=side.orientation)


def _trace_parent(trace: nodes.Function, facet: nodes.Domain) -> nodes.Domain:
    match trace.argument_spaces:
        case (nodes.AbstractSpace(domain=nodes.Domain() as parent, value_shape=()),):
            pass
        case _:
            raise ValueError("Expected a trace operator with one scalar field argument")

    if (
        parent.dimension != facet.dimension + 1
        or parent.geometric_dimension != facet.geometric_dimension
    ):
        raise ValueError("Facet and parent dimensions are incompatible")

    return parent


def _facet_form(
    opened: types.OpenForm,
    facet: nodes.Domain,
    sides: tuple[Side, ...],
    trace: nodes.Function,
    normal: nodes.Function | None,
) -> nodes.Form:
    if not sides or trace.domain != facet or trace.value_shape != (len(sides),):
        raise ValueError("Expected one trace component per side on the integration facet")

    parent = _trace_parent(trace, facet)

    if normal is not None and (
        normal.domain != facet or normal.value_shape != (len(sides), facet.geometric_dimension)
    ):
        raise ValueError("Expected one ambient normal per side on the integration facet")

    cells = tuple(_cell(side.x, parent) for side in sides)
    facets = tuple(
        entity_vertices(K, facet.dimension, selection(s.number)[0], selection(s.orientation)[0])[0]
        for K, s in zip(cells, sides, strict=True)
    )
    if len(set(facets)) != 1:
        raise ValueError("All sides must share a reference facet")

    # Arguments and free coefficients need independent DOFs on each parent.
    bindings = tuple(
        cache(partial(_bind, region=parent, cell=K, side=i)) for i, K in enumerate(cells)
    )
    slots = []
    for arg in opened.arguments:
        fields = tuple(map_argument(bind, arg) for bind in bindings)
        slots.append(fields[0] if len(fields) == 1 else fields)

    @cache
    def geometry(i: int):
        side = sides[i]
        area = reference_facet_area_vector(cells[i], side.number)
        return conormal_density(side.x, area)

    def reconstruct(node: nodes.AbstractExpression) -> nodes.AbstractExpression | None:
        match node:
            case nodes.Partial(op, (nodes.AbstractExpression() as field,)) if op == trace:
                return tensor(
                    tuple(
                        _restrict(_cell_expression(field, parent, side.x, bind), side)
                        for side, bind in zip(sides, bindings, strict=True)
                    )
                )
            case nodes.Function() if node == normal:
                return tensor(
                    tuple(_restrict(geometry(i)[0], side) for i, side in enumerate(sides))
                )
            case nodes.Integral(f, domain):
                if domain != facet:
                    raise ValueError("Integral belongs to another facet")

                # Both charts describe the same measure. Count it only once.
                ds = _restrict(geometry(0)[1], sides[0])
                return integral(algorithms.top_down(f, reconstruct) * ds, facets[0])
            case nodes.Function(domain=nodes.Domain()):
                raise ValueError("Unrecognised facet field or missing trace")
            case _:
                return None

    return form(algorithms.top_down(opened.body, reconstruct), *slots)


def pull_back(
    a: nodes.Form,
    x: nodes.Function | tuple[Side, ...],
    *,
    trace: nodes.Function | None = None,
    normal: nodes.Function | None = None,
) -> nodes.Form:
    """Express a finite element form in the coordinates of a cell or its facet.

    For a facet integral, supply the parent sides in trace component order.
    Pass the trace operator after space substitution and optionally the normal
    field. Each argument acquires one copy per side, in the same order.
    """
    body, arguments = open_scope(a)
    body = expand_applications(body)
    region = body.integration_domain if isinstance(body, nodes.Integral) else body.domain
    if not isinstance(region, nodes.Domain):
        raise ValueError("Expected a single named domain")

    if isinstance(x, tuple):
        if trace is None:
            raise ValueError("Supply the trace operator for the facet")

        return _facet_form(types.OpenForm(body, arguments), region, x, trace, normal)

    if trace is not None or normal is not None:
        raise ValueError("Trace and normal require facet sides")

    bind = cache(partial(_bind, region=region, cell=_cell(x, region)))
    slots = tuple(map_argument(bind, arg) for arg in arguments)
    return form(_cell_expression(body, region, x, bind), *slots)
