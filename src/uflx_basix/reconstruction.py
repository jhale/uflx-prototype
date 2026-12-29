# SPDX-License-Identifier: MIT
"""Represent continuous fields on a single parametrised Basix cell."""

from collections.abc import Mapping
from functools import cache

from basix.finite_element import FiniteElement

from uflx import algorithms, nodes, types
from uflx._src.extension import map_argument
from uflx.binding import open_scope
from uflx.calculus import curl, gradient
from uflx.forms import form, function, tensor_product
from uflx.passes import expand_applications
from uflx.tensors import inverse, transpose
from uflx_extensions.reference_geometry import div_flux, flux, grad, integrate, piola_scale

from .cells import BasixCell
from .spaces import BasixSpace, function_space


def reference_field(
    field: nodes.Function, cell: BasixCell, element: FiniteElement
) -> nodes.Function:
    """Identify the reference coefficients independently of the coordinate field."""
    space = field.space
    if not isinstance(space, nodes.FunctionSpace) or space.domain.dimension != cell.dimension:
        raise ValueError("Expected a continuous field of the cell's intrinsic dimension")

    basis = function_space(cell, element, scalar_type=space.scalar_type)
    label = (
        "reference",
        space.domain.label,
        space.domain.geometric_dimension,
        space.label,
        field.label,
    )
    if not basis.value_shape and space.value_shape and basis.law == ((), 0):
        return function(tensor_product(basis, space.values), label)

    rank = len(basis.law[0])
    shape = (
        basis.value_shape[: len(basis.value_shape) - rank]
        + (space.domain.geometric_dimension,) * rank
    )
    if space.value_shape != shape:
        raise ValueError("Element and physical field have incompatible value shapes")

    return function(basis, label)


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


def reference_form(
    a: nodes.Form,
    coordinates: nodes.Function,
    spaces: Mapping[nodes.FunctionSpace, FiniteElement],
) -> nodes.Form:
    """Reconstruct a cell integral or field-valued form before basis expansion."""
    x = coordinates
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
        if not isinstance(field, nodes.Function) or not isinstance(
            field.space, nodes.FunctionSpace
        ):
            raise ValueError("Expected a continuous function")

        if field.domain != region:
            raise ValueError("Field belongs to another domain")

        if field.space not in spaces:
            raise ValueError(f"No element for space {field.space.label!r}")

        return reference_field(field, cell, spaces[field.space])

    def piola_source(
        value: nodes.AbstractExpression, law: types.TransformationLaw
    ) -> nodes.AbstractExpression | None:
        # Scalar multiplication commutes with either vector Piola map.
        scale = None
        if isinstance(value, nodes.Product):
            a, b = value.first, value.second
            scale, value = (a, b) if a.value_shape == () else (b, a)

        match value:
            case nodes.Function(space=nodes.FunctionSpace()):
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
            case nodes.Function(space=nodes.FunctionSpace()):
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
