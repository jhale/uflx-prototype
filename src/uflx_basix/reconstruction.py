# SPDX-License-Identifier: MIT
"""Represent continuous fields on a parametrised Basix cell or facet."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import cache, partial
from typing import overload

from uflx import algorithms, nodes, types
from uflx._src.extension import argument_leaves, coefficient_space, facet_symbols, map_argument
from uflx.binding import occurs_in_values, open_scope, value_substitution
from uflx.calculus import curl, gradient
from uflx.forms import form, function, mapped_space, tensor_product
from uflx.geometry import (
    ambient_dimension,
    composition,
    contravariant_piola,
    covariant_piola,
    intrinsic_dimension,
    normals,
    reference_value,
    transform_components,
)
from uflx.geometry import pull_back as compose
from uflx.passes import apply_gradients, expand_applications, expand_pull_backs
from uflx.tensors import transpose
from uflx_extensions.reference_geometry import (
    conormal_density,
    div_flux,
    flux,
    grad,
    integrate,
    piola_scale,
)

from ._layout import split_value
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


def bind_reference_fields(
    opened: types.OpenForm,
) -> tuple[types.OpenForm, dict[nodes.Function, nodes.Function]]:
    """Bind the reference coefficients of a lowered mesh form.

    Keep the original field for each reference input so callers can supply
    free DOFs using the physical field. An unused slot still has a basis.
    """
    body, arguments = opened
    originals: dict[nodes.Function, nodes.Function] = {}
    reads: dict[nodes.AbstractExpression, nodes.Function] = {}

    @cache
    def bind(field: nodes.Function | nodes.Conjugate) -> nodes.Function:
        if not isinstance(field, nodes.Function):
            raise ValueError("Expected real function arguments")

        space = field.mapped_space
        if space is None:
            return field

        read: nodes.AbstractExpression = reference_value(field, space)
        source = space.reference_space
        if isinstance(source.domain, tuple):
            cell = space.domain.topology[0]
            source = mapped_space(source, cell.source, composition)
            if read.domain != cell.source:
                read = compose(read, cell)

        reference = function(source, ("reference", field))
        reads[read] = reference
        originals[reference] = field
        return reference

    slots = tuple(map_argument(bind, arg) for arg in arguments)
    for node in algorithms.walk(body):
        if isinstance(node, nodes.Function) and node.mapped_space is not None:
            _ = bind(node)

    if reads:
        body = value_substitution(reads)(body)

    return types.OpenForm(body, slots), originals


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
    reference = transform_components(field, space.law, J, inverse_map=True)
    result = _interpolate_cell(reference, V)
    return transform_components(result, space.law, J)


def _cell(x: nodes.Function, region: nodes.Domain | nodes.Mesh) -> BasixCell:
    cell = x.domain
    if not isinstance(cell, BasixCell) or x.scalar_type != "real" or x.argument_spaces:
        raise ValueError("Expected real coordinates on a Basix cell")

    if isinstance(region, nodes.Mesh) and region.coordinate_function != x:
        raise ValueError("Expected the coordinate field of the mesh")

    if intrinsic_dimension(region) != cell.dimension or x.value_shape != (
        ambient_dimension(region),
    ):
        raise ValueError("Coordinate dimensions do not match the domain")

    return cell


def _bind(
    field: nodes.Function | nodes.Conjugate,
    *,
    region: nodes.Domain | nodes.Mesh,
    cell: BasixCell,
    fields: Mapping[nodes.Function, nodes.Function] | None = None,
    side: int | None = None,
) -> nodes.Function:
    if not isinstance(field, nodes.Function):
        raise ValueError("Expected a real field argument")

    if field.domain != region:
        raise ValueError("Field belongs to another domain")

    if fields is None:
        return reference_field(field, cell, side=side)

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
    region: nodes.Domain | nodes.Mesh,
    x: nodes.AbstractExpression,
    bind: Callable[[nodes.Function], nodes.Function],
    *,
    density: nodes.AbstractExpression | None = None,
    incidence: Callable[[nodes.AbstractExpression], nodes.AbstractExpression | None] | None = None,
) -> nodes.AbstractExpression:
    """Express fields and differential operators in the coordinates of one domain."""

    def piola_source(
        value: nodes.AbstractExpression, law: types.TransformationLaw
    ) -> nodes.AbstractExpression | None:
        # Scalar multiplication commutes with either vector Piola map.
        scale = None
        if isinstance(value, nodes.Product):
            a, b = value.first, value.second
            scale, value = (a, b) if a.value_shape == () else (b, a)

        match value:
            case nodes.Function(
                space=nodes.MappedSpace(law=actual), domain=nodes.Domain() | nodes.Mesh()
            ) if actual == law:
                q = bind(value)
            case _:
                return None

        if scale is None:
            return q

        return algorithms.top_down(scale, reconstruct) * q

    def coefficient(node: nodes.AbstractExpression) -> nodes.Function | None:
        match node:
            case nodes.PullBack(nodes.Function() as field) if coefficient_space(node) is not None:
                return bind(field)
            case _:
                return None

    def reconstruct(node: nodes.AbstractExpression) -> nodes.AbstractExpression | None:
        if incidence is not None:
            value = incidence(node)
            if value is not None:
                return value

        match node:
            case nodes.PullBack(_, nodes.Mesh() as mesh, inverse=True):
                # An explicit push-forward already contains a reference expression.
                # Bind its reads without transforming its gradients twice.
                local = expand_pull_backs(compose(node, mesh[0]))
                return expand_pull_backs(algorithms.top_down(local, coefficient))
            case Interpolate(expression=f, space=space) if space.domain == region:
                if isinstance(region, nodes.Mesh) and f.domain == region.ambient_domain:
                    from uflx.geometry import domain_map

                    field = compose(f, domain_map(region.topology, x, region.ambient_domain))
                else:
                    field = algorithms.top_down(f, reconstruct)

                return _interpolant(field, space, x)
            case nodes.Function(
                space=nodes.MappedSpace(law=law), domain=nodes.Domain() | nodes.Mesh()
            ):
                return transform_components(bind(node), law, gradient(x))
            case nodes.Function(domain=nodes.Domain() | nodes.Mesh()):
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

    # Reuse the first chart's area factor when its conormal is already needed.
    normal_values = {}
    density = None
    for i, n in enumerate(normals(facet)):
        if not occurs_in_values(n, opened.body):
            continue

        area = reference_facet_area_vector(cells[i], sides[i].number)
        direction, scale = conormal_density(sides[i].x, area)
        normal_values[n] = compose(direction, charts[i])
        if i == 0:
            density = compose(scale, charts[i])

    def incidence(node):
        """Resolve side symbols while changing the domain of enclosing derivatives."""
        match node:
            case nodes.Partial(op, (nodes.AbstractExpression() as field,)) if op in operators:
                i = operators[op]
                value = _reconstruct(field, facet.parents[i], sides[i].x, bindings[i])
                return value if value.domain is None else compose(value, charts[i])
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
    return form(algorithms.top_down(apply_gradients(body), sample), *slots)


@overload
def pull_back(a: nodes.Form, x: nodes.Function | tuple[Side, ...]) -> nodes.Form: ...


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
) -> nodes.AbstractExpression:
    """Express a form or a field expression in reference coordinates.

    For an expression, pass the reference functions explicitly, for example
    ``pull_back(divergence(q), x, {q: q_hat})``. The physical space supplies
    the transformation law. The result is free in x and q_hat. Parameters
    with no spatial domain need no binding. Use a named domain or a mesh
    whose coordinate field is x on a single reference cell.

    Forms determine their reference slots from their argument declarations.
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
    if not isinstance(region, nodes.Domain | nodes.Mesh):
        raise ValueError("Expected a single physical domain")

    if isinstance(region, nodes.Mesh) and fields is None:
        raise ValueError("Expected a single named domain")

    if isinstance(x, tuple):
        if not isinstance(region, nodes.Domain) or not region.parents:
            raise ValueError("Expected a facet domain")

        return _facet_form(types.OpenForm(body, arguments), region, x)

    if isinstance(region, nodes.Domain) and region.parents:
        raise ValueError("Expected coordinate charts for the facet sides")

    cell = _cell(x, region)
    bind = cache(partial(_bind, region=region, cell=cell, fields=fields))
    result = _reconstruct(body, region, x, bind)
    if fields is not None:
        return result

    slots = tuple(map_argument(bind, arg) for arg in arguments)
    return form(result, *slots)
