# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from collections.abc import Iterator
from itertools import product
from typing import cast, overload

from . import nodes, types
from .arithmetic import square_root
from .calculus import gradient
from .forms import function, partial
from .indices import derived_indices
from .literals import num
from .maps import Interface, Subentity, as_domain, physical_components, pull_back
from .nodes import domains
from .spaces import dual_space, function_space, tensor_product
from .tensors import component_tensor, determinant, gram, indexed, tensor


def facet_symbols(facet: nodes.Domain) -> tuple[nodes.Function, nodes.Function]:
    """Construct the scalar trace and ambient normal used on a named facet."""
    if facet.parents == ():
        raise ValueError("Expected a facet with incident sides")

    parent = facet.parents[0]
    if any(p != parent for p in facet.parents):
        raise ValueError("A common trace requires all sides to belong to the same domain")

    count = len(facet.parents)
    scalar = function_space("uflx.facet.scalar", parent, ())
    values = function_space("uflx.facet.values", facet, (count,))
    vectors = function_space("uflx.facet.vectors", facet, (count, facet.geometric_dimension))
    dual = dual_space(scalar)
    assert isinstance(dual, nodes.AbstractSpace)
    trace = function(tensor_product(dual, values), "T")
    return trace, function(vectors, "n")


def traces(
    expression: nodes.AbstractExpression, facet: nodes.Domain
) -> tuple[nodes.AbstractExpression, ...]:
    """Restrict each component of a parent field to the ordered sides of a facet."""
    trace, _ = facet_symbols(facet)
    axes = derived_indices("trace", (expression,), len(expression.value_shape))
    values = component_tensor(partial(trace, expression[axes]), *axes)
    return tuple(values[i] for i in range(len(facet.parents)))


def normals(facet: nodes.Domain) -> tuple[nodes.AbstractExpression, ...]:
    """Return the outward unit conormal of each incident side in ambient coordinates."""
    _, normal = facet_symbols(facet)
    return tuple(normal[i] for i in range(len(facet.parents)))


def intrinsic_dimension(domain: types.FieldDomain | Subentity | Interface) -> int:
    """Return the intrinsic dimension of a domain or physical subentity."""
    return domains.intrinsic_dimension(as_domain(domain))


def coordinate_shape(domain: types.FieldDomain | Subentity | Interface) -> tuple[int, ...]:
    """Return the shape of an ambient coordinate."""
    return domains.coordinate_shape(as_domain(domain))


def ambient_dimension(domain: types.FieldDomain | Subentity | Interface) -> int:
    """Return the number of ambient coordinate components."""
    return domains.ambient_dimension(as_domain(domain))


def cell_choices(
    domain: types.FieldDomain,
) -> Iterator[types.Argument[nodes.CellMap | nodes.ValueSpace]]:
    """Enumerate ordered cell choices without flattening nested or repeated factors."""
    match domain:
        case tuple():
            yield from product(*(cell_choices(factor) for factor in domain))
        case nodes.Mesh() | nodes.AbstractTopology():
            yield from domain
        case nodes.ValueSpace():
            yield domain
        case _:
            raise TypeError("expected a field domain", domain)


def coordinate_ranges(factors: tuple[types.FieldDomain, ...]) -> Iterator[range]:
    """Locate consecutive factors in a packed point, including zero-width factors."""
    start = 0
    for factor in factors:
        stop = start + domains.ambient_dimension(factor)
        yield range(start, stop)
        start = stop


def jacobian(map: types.Map | Subentity) -> nodes.Gradient:
    """Differentiate the parameterisation with respect to its source coordinates."""
    source = map.reference if isinstance(map, Subentity) else map.source
    if not (isinstance(source, tuple) or nodes.is_coordinate_domain(source)):
        raise TypeError("geometry requires a coordinate parameter domain")

    return gradient(map.parameterisation, source)


def density(map: types.Map | Subentity) -> nodes.AbstractExpression:
    """Return the local measure scaling, including for embedded domains."""
    J = jacobian(map)
    matrix: nodes.AbstractExpression
    source = domains.coordinate_shape(J.domain)

    # Coordinate validation guarantees fixed extents for the parameterisation.
    target = cast(tuple[int, ...], J.expression.value_shape)

    if len(source) != 1 or len(target) != 1:
        # Keep the Jacobian tensorial. Only the volume calculation needs a matrix.
        if 0 in source or 0 in target:
            return num(int(0 in source))

        rows = product(*(range(n) for n in target))
        columns = tuple(product(*(range(n) for n in source)))
        matrix = tensor(
            tuple(tensor(tuple(indexed(J, *row, *col) for col in columns)) for row in rows)
        )
    else:
        matrix = J

    if matrix.value_shape[0] == matrix.value_shape[1]:
        return abs(determinant(matrix))

    return square_root(determinant(gram(matrix)))


@overload
def conormal(facet: Subentity) -> nodes.Transport: ...


@overload
def conormal(facet: Interface) -> tuple[nodes.Transport, ...]: ...


def conormal(facet: Subentity | Interface) -> nodes.Transport | tuple[nodes.Transport, ...]:
    """Outward unit conormal on a physical facet, or one per interface side."""
    if isinstance(facet, tuple):
        mesh = as_domain(facet)
        return tuple(physical_components(_conormal(side), mesh) for side in facet)

    return physical_components(_conormal(facet), as_domain(facet))


def _conormal(facet: Subentity) -> nodes.AbstractExpression:
    """Transport a facet's reference conormal and normalise it in physical space."""
    from .arithmetic import square_root
    from .tensors import inverse, transpose

    if facet.reference_conormal is None or not isinstance(facet.cell.target, nodes.Mesh):
        raise ValueError("conormal requires a physical facet")

    inverse_jacobian = pull_back(inverse(jacobian(facet.cell)), facet.inclusion)
    normal = transpose(inverse_jacobian) @ facet.reference_conormal

    return normal / square_root(normal @ normal)
