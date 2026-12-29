# SPDX-License-Identifier: MIT
"""Represent continuous fields on a single parametrised Basix cell."""

from functools import cache

from uflx import algorithms, nodes, types
from uflx._src.extension import map_argument
from uflx.binding import open_scope
from uflx.calculus import curl, gradient
from uflx.forms import form, function, tensor_product
from uflx.passes import expand_applications
from uflx.tensors import inverse, transpose
from uflx_extensions.reference_geometry import div_flux, flux, grad, integrate, piola_scale

from .cells import BasixCell
from .spaces import BasixSpace, element_and_value


def reference_field(field: nodes.Function, cell: BasixCell) -> nodes.Function:
    """Identify a physical field's coefficients on the selected reference cell."""
    basis, values = element_and_value(field.space)
    if basis is None or not isinstance(basis.domain, nodes.Domain):
        raise ValueError("Expected a Basix space on a named domain")

    reference = BasixSpace(cell, basis.element_data, basis.scalar_type)
    label = ("reference", basis.domain.label, basis.domain.geometric_dimension, field.label)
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


def pull_back(a: nodes.Form, x: nodes.Function) -> nodes.Form:
    """Express a finite element form in the reference coordinates of x.

    The arguments and free fields carry their Basix elements. Pull back
    before discretisation so the result still has ordinary field arguments.
    """
    cell = x.domain
    if not isinstance(cell, BasixCell) or x.scalar_type != "real" or x.argument_spaces:
        raise ValueError("Expected real coordinates on a Basix cell")

    body, arguments = open_scope(a)
    region = body.integration_domain if isinstance(body, nodes.Integral) else body.domain
    if not isinstance(region, nodes.Domain):
        raise ValueError("Expected a single named domain")

    if region.dimension != cell.dimension or x.value_shape != (region.geometric_dimension,):
        raise ValueError("Coordinate dimensions do not match the domain")

    @cache
    def bind(field: nodes.Function | nodes.Conjugate) -> nodes.Function:
        if not isinstance(field, nodes.Function):
            raise ValueError("Expected a real field argument")

        if field.domain != region:
            raise ValueError("Field belongs to another domain")

        return reference_field(field, cell)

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

                if cell.dimension == 2:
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

    slots = tuple(map_argument(bind, arg) for arg in arguments)
    return form(algorithms.top_down(expand_applications(body), reconstruct), *slots)
