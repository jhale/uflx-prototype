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
from .forms import apply, variable
from .indices import derived_indices
from .literals import num
from .maps import physical_components, pull_back
from .nodes import domains
from .nodes.maps import Coordinates
from .spaces import euclidean_space, function_space, linear_map_space
from .tensors import component_tensor, determinant, gram, indexed, tensor


def trace_operators(facet: nodes.Domain) -> tuple[nodes.Variable, ...]:
    """One scalar restriction operator per incidence, including repeated parents."""
    if facet.parents == ():
        raise ValueError("Expected a facet with incident sides")

    values = function_space("uflx.facet.values", facet, euclidean_space())
    operators = []
    for i, parent in enumerate(facet.parents):
        scalar = function_space("uflx.facet.scalar", parent, euclidean_space())
        operators.append(variable(("T", i), linear_map_space(scalar, values)))

    return tuple(operators)


def traces(
    expression: nodes.AbstractExpression | tuple[nodes.AbstractExpression, ...], facet: nodes.Domain
) -> tuple[nodes.AbstractExpression, ...]:
    """Restrict one common field or one field per parent in incidence order."""
    operators = trace_operators(facet)
    fields = expression if isinstance(expression, tuple) else (expression,) * len(operators)
    if len(fields) != len(operators):
        raise ValueError("Expected one field per facet side")

    result = []
    for op, field in zip(operators, fields, strict=True):
        axes = derived_indices("trace", (field,), len(field.value_shape))
        result.append(component_tensor(apply(op, field[axes]), *axes))

    return tuple(result)


def normals(facet: nodes.Domain) -> tuple[nodes.Variable, ...]:
    """Return the outward unit conormal of each incident side in ambient coordinates."""
    if facet.parents == ():
        raise ValueError("Expected a facet with incident sides")

    vectors = function_space("uflx.facet.vectors", facet, facet.ambient)
    return tuple(variable(("n", i), vectors) for i in range(len(facet.parents)))


def cell_choices(
    domain: types.FieldDomain,
) -> Iterator[types.Argument[nodes.Inclusion | nodes.EuclideanSpace]]:
    """Enumerate ordered cell choices without flattening nested or repeated factors."""
    match domain:
        case tuple():
            yield from product(*(cell_choices(factor) for factor in domain))
        case nodes.Domain() | nodes.AbstractReferenceCell() | nodes.DisjointUnion():
            yield from domain
        case nodes.EuclideanSpace():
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


def change_variables(
    a: nodes.AbstractExpression, coordinates: nodes.AbstractExpression
) -> nodes.AbstractExpression:
    """Change variables in an integral and nested integrals over the same region."""
    from .algorithms.rewriting import bottom_up
    from .arithmetic import total
    from .calculus import integral
    from .maps import cell_map
    from .nodes.domains import intrinsic_dimension, is_coordinate_target, validate_coordinates
    from .rules.integration import reference_integral

    body = a.opened.body if isinstance(a, nodes.Operator) else a
    if not isinstance(body, nodes.Integral):
        raise TypeError("expected an integral or an operator binding an integral")

    source = coordinates.domain
    target = body.integration_domain
    if not (
        nodes.is_coordinate_domain(source) or isinstance(source, nodes.DisjointUnion)
    ) or not is_coordinate_target(target):
        raise ValueError("expected reference coordinates and a named or coordinate target")

    if intrinsic_dimension(source) != intrinsic_dimension(target):
        raise ValueError("source and target dimensions must agree")

    validate_coordinates(coordinates, target)
    if isinstance(source, nodes.AbstractReferenceCell | nodes.DisjointUnion) and isinstance(
        target, nodes.Domain
    ):
        cells = tuple(cell_map(target, i, coordinates) for i in range(len(source.cell_types)))
    elif isinstance(source, nodes.DisjointUnion):
        raise TypeError("multiple cells require a named target")
    else:
        cells = ()

    def transform(node: nodes.AbstractExpression) -> nodes.AbstractExpression:
        if not isinstance(node, nodes.Integral) or node.integration_domain != target:
            return node

        if cells != ():
            return total(reference_integral(node.expression, cell) for cell in cells)

        value = pull_back(node.expression, coordinates, target=target)
        assert nodes.is_coordinate_domain(source)
        return integral(value * density(coordinates), source)

    return bottom_up(a, transform)


def jacobian(
    map: nodes.AbstractExpression | Coordinates | nodes.Inclusion | nodes.Domain,
) -> nodes.Gradient:
    """Differentiate the parameterisation with respect to its source coordinates."""
    from .maps import cell_coordinates

    if isinstance(map, nodes.AbstractExpression):
        return gradient(map)

    source = map.source
    if not (isinstance(source, tuple) or nodes.is_coordinate_domain(source)):
        raise TypeError("geometry requires a coordinate parameter domain")

    if isinstance(map, nodes.Domain):
        assert isinstance(map.coordinates, nodes.AbstractExpression)
        return gradient(map.coordinates, source)

    x = cell_coordinates(map) if isinstance(map, nodes.Inclusion) else map.expression
    return gradient(x, source)


def density(
    map: nodes.AbstractExpression | Coordinates | nodes.Inclusion | nodes.Domain,
) -> nodes.AbstractExpression:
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
    inclusion: Coordinates,
    reference_normal: nodes.AbstractExpression | None,
    *,
    domain: nodes.Domain | None = None,
) -> nodes.PullBack:
    """Transform an outward reference normal or area vector to a unit conormal."""
    from .tensors import inverse

    source = inclusion.source
    if (
        reference_normal is None
        or not isinstance(cell.target, nodes.Domain)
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
    normal = reference_normal @ inverse_jacobian
    return physical_components(normal / square_root(normal @ normal), cell, inclusion, domain)
