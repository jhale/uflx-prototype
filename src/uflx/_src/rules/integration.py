# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""I01. Mesh integrals as sums over reference cells."""

from __future__ import annotations

from functools import reduce

from .. import nodes, types
from ..algorithms.rewriting import top_down
from ..arithmetic import multiply, total
from ..binding.substitution import replace
from ..calculus import coordinate, gradient, integral_operator
from ..forms import partial
from ..geometry import cell_choices, coordinate_ranges, density
from ..literals import zero
from ..maps import cell_coordinates, domain_map, pull_back
from ..nodes.arguments import argument_leaves, map_argument
from ..nodes.domains import ambient_domain
from ..spaces import function_space
from ..tensors import inverse, tensor
from .coordinates import coordinate_entries, coordinate_projection


def reference_operator(I: nodes.Integral, reference: types.SpatialDomain) -> nodes.Integral:
    """Transport a complete integral, retaining its declared integrand space."""
    W = I.integrands
    if I.domain is not None or W.domain is None:
        raise ValueError("expected a complete integral")

    if isinstance(W, nodes.FunctionSpace):
        # A repeated physical factor can select different cells in each position.
        local = function_space(W.label, reference, W.value_shape, scalar_type=W.scalar_type)
    else:
        domains = dict(zip(argument_leaves(W.domain), argument_leaves(reference), strict=True))
        local = replace(W, domains)
        assert isinstance(local, nodes.AbstractSpace)

    return integral_operator(local, reference)


def reference_integral(
    I: nodes.Integral, f: nodes.AbstractExpression, cell: nodes.Inclusion
) -> nodes.AbstractExpression:
    """Express one local mesh cell's integral on its reference cell."""
    D = cell.target
    if not isinstance(D, nodes.Chart):
        raise TypeError("reference integration requires a physical cell")

    if I.integration_domain != D:
        raise ValueError("cell and integral belong to different charts")

    ambient = ambient_domain(D)
    mapping = (
        domain_map(cell.source, cell_coordinates(cell), ambient) if f.domain == ambient else cell
    )

    integrand = pull_back(f, mapping) * density(cell)
    return partial(reference_operator(I, cell.source), integrand)


def _source(chart: nodes.Inclusion | nodes.ValueSpace) -> nodes.CoordinateDomain:
    return chart.source if isinstance(chart, nodes.Inclusion) else chart


def _product_geometry(
    charts: tuple[types.Argument[nodes.Inclusion | nodes.ValueSpace], ...],
) -> tuple[
    tuple[types.SpatialDomain, ...], nodes.AbstractExpression, tuple[nodes.AbstractExpression, ...]
]:
    """Build the physical point and separate measure factors on a product cell."""
    reference = tuple(map_argument(_source, chart) for chart in charts)
    position: list[nodes.AbstractExpression] = []
    weights: list[nodes.AbstractExpression] = []
    x = coordinate(reference)
    spans = coordinate_ranges(argument_leaves(reference))

    for chart, span in zip(argument_leaves(charts), spans, strict=True):
        match chart:
            case nodes.Inclusion(target=nodes.Chart() as mesh):
                projection = coordinate_projection(reference, chart.source, span)
                value = pull_back(cell_coordinates(chart), projection)
                position.extend(coordinate_entries(value, mesh))
                weights.append(pull_back(density(chart), projection))
            case _:
                # Reference factors already occupy their packed coordinate range.
                position.extend(x[i] for i in span)

    point = tensor(tuple(position)) if len(position) > 0 else zero((0,), (), (), "real")
    return reference, point, tuple(weights)


def _sample_coordinates(
    f: nodes.AbstractExpression,
    coordinate: nodes.Coordinate,
    point: nodes.AbstractExpression,
    reference: tuple[types.SpatialDomain, ...],
) -> nodes.AbstractExpression:
    """Replace the product coordinate only within the current integration scope."""

    def sample(node: nodes.AbstractExpression) -> nodes.AbstractExpression | None:
        # A domain-independent subexpression may itself bind a different integration point.
        if node.domain is None:
            return node

        if node == coordinate:
            return point

        if isinstance(node, nodes.Gradient) and node.expression == coordinate:
            # On an embedded product the coordinate gradient projects onto its tangent space.
            J = gradient(point, reference)
            return J @ inverse(J)

        if node.is_pointwise:
            return None

        raise ValueError("product integrand requires a reference representation", node)

    return top_down(f, sample)


def reference_product(I: nodes.Integral, f: nodes.AbstractExpression) -> nodes.AbstractExpression:
    """Pull a coordinate kernel and its measure back to a fixed product of cells."""
    domain = I.integration_domain
    assert isinstance(domain, tuple)
    x = coordinate(domain)
    pieces = []

    for charts in cell_choices(domain):
        assert isinstance(charts, tuple)
        reference, point, weights = _product_geometry(charts)
        value = _sample_coordinates(f, x, point, reference)
        local = reference_operator(I, reference)
        pieces.append(partial(local, reduce(multiply, weights, value)))

    return total(pieces)
