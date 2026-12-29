# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from collections.abc import Iterator
from itertools import product
from typing import cast

from . import nodes, types
from .arithmetic import square_root
from .calculus import gradient
from .forms import function, partial
from .indices import derived_indices
from .literals import num
from .maps import physical_components, pull_back
from .nodes import domains
from .spaces import dual_space, function_space, tensor_product
from .tensors import component_tensor, determinant, gram, indexed, tensor


def facet_symbols(facet: nodes.Domain) -> tuple[nodes.Function, ...]:
    """One scalar restriction operator per incidence, including repeated parents."""
    if facet.parents == ():
        raise ValueError("Expected a facet with incident sides")

    values = function_space("uflx.facet.values", facet, ())
    operators = []
    for i, parent in enumerate(facet.parents):
        scalar = function_space("uflx.facet.scalar", parent, ())
        dual = dual_space(scalar)
        assert isinstance(dual, nodes.AbstractSpace)
        operators.append(function(tensor_product(dual, values), ("T", i)))

    return tuple(operators)


def traces(
    expression: nodes.AbstractExpression | tuple[nodes.AbstractExpression, ...], facet: nodes.Domain
) -> tuple[nodes.AbstractExpression, ...]:
    """Restrict one common field or one field per parent in incidence order."""
    operators = facet_symbols(facet)
    fields = expression if isinstance(expression, tuple) else (expression,) * len(operators)
    if len(fields) != len(operators):
        raise ValueError("Expected one field per facet side")

    result = []
    for op, field in zip(operators, fields, strict=True):
        axes = derived_indices("trace", (field,), len(field.value_shape))
        result.append(component_tensor(partial(op, field[axes]), *axes))

    return tuple(result)


def normals(facet: nodes.Domain) -> tuple[nodes.Function, ...]:
    """Return the outward unit conormal of each incident side in ambient coordinates."""
    if facet.parents == ():
        raise ValueError("Expected a facet with incident sides")

    vectors = function_space("uflx.facet.vectors", facet, (facet.geometric_dimension,))
    return tuple(function(vectors, ("n", i)) for i in range(len(facet.parents)))


def intrinsic_dimension(domain: types.FieldDomain) -> int:
    """Return the intrinsic dimension of a domain."""
    return domains.intrinsic_dimension(domain)


def coordinate_shape(domain: types.FieldDomain) -> tuple[int, ...]:
    """Return the shape of an ambient coordinate."""
    return domains.coordinate_shape(domain)


def ambient_dimension(domain: types.FieldDomain) -> int:
    """Return the number of ambient coordinate components."""
    return domains.ambient_dimension(domain)


def cell_choices(
    domain: types.FieldDomain,
) -> Iterator[types.Argument[nodes.Inclusion | nodes.ValueSpace]]:
    """Enumerate ordered cell choices without flattening nested or repeated factors."""
    match domain:
        case tuple():
            yield from product(*(cell_choices(factor) for factor in domain))
        case nodes.Chart() | nodes.AbstractTopology():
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


def jacobian(map: nodes.DomainMap | nodes.Inclusion | nodes.Chart) -> nodes.Gradient:
    """Differentiate the parameterisation with respect to its source coordinates."""
    from .maps import cell_coordinates

    source = map.source
    if not (isinstance(source, tuple) or nodes.is_coordinate_domain(source)):
        raise TypeError("geometry requires a coordinate parameter domain")

    x = cell_coordinates(map) if isinstance(map, nodes.Inclusion) else map.expression
    return gradient(x, source)


def density(map: nodes.DomainMap | nodes.Inclusion | nodes.Chart) -> nodes.AbstractExpression:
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

    return measure_density(matrix)


def piola_scale(J: nodes.AbstractExpression) -> nodes.AbstractExpression:
    """Signed determinant for square maps, positive density for immersions."""
    n, k = J.value_shape
    if n == k:
        return determinant(J)

    return square_root(determinant(gram(J)))


def measure_density(J: nodes.AbstractExpression) -> nodes.AbstractExpression:
    """Positive measure factor for a matrix of coordinate derivatives."""
    n, k = J.value_shape
    scale = piola_scale(J)
    return abs(scale) if n == k else scale


def conormal(
    cell: nodes.Inclusion,
    inclusion: nodes.DomainMap,
    reference_normal: nodes.AbstractExpression | None,
    *,
    chart: nodes.Chart | None = None,
) -> nodes.PushForward:
    """Transform an outward reference normal and normalise it on the induced chart."""
    from .tensors import inverse, transpose

    source = inclusion.source
    if (
        reference_normal is None
        or not isinstance(cell.target, nodes.Chart)
        or not isinstance(source, nodes.AbstractReferenceCell)
        or source.dimension + 1 != cell.source.dimension
    ):
        raise ValueError("conormal requires a physical facet")

    if reference_normal.domain not in (None, source):
        raise ValueError("reference conormal has the wrong domain")

    if reference_normal.value_shape != (cell.source.dimension,):
        raise ValueError("reference conormal has the wrong shape")

    if reference_normal.scalar_type != "real" or reference_normal.argument_spaces != ():
        raise ValueError("reference conormal must be a real field without arguments")

    if reference_normal.free_indices != ():
        raise ValueError("reference conormal must have no free indices")

    inverse_jacobian = pull_back(inverse(jacobian(cell)), inclusion)
    normal = transpose(inverse_jacobian) @ reference_normal
    return physical_components(normal / square_root(normal @ normal), cell, inclusion, chart)
