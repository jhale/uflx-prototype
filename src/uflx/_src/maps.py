# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from . import nodes, types
from .nodes.domains import ambient_domain, reference_topology


def cell_map(target: nodes.AbstractTopology | nodes.DomainMap, slot: int) -> nodes.Inclusion:
    """Select one fixed cell of a topology or chart."""
    return nodes.Inclusion(target, slot)


def cell_coordinates(cell: nodes.Inclusion) -> nodes.AbstractExpression:
    """Restrict the chart's coordinate field to the selected reference cell."""
    chart = cell.target
    if not isinstance(chart, nodes.DomainMap):
        raise TypeError("cell coordinates require a physical chart")

    if chart.source == cell.source:
        return chart.expression

    return pull_back(chart.expression, reference_topology(chart)[cell.slot])


def domain_map(
    source: nodes.CoordinateDomain | nodes.AbstractTopology | tuple[types.SpatialDomain, ...],
    expression: nodes.AbstractExpression,
    target: types.Argument[nodes.CoordinateDomain] | nodes.Domain,
) -> nodes.DomainMap:
    """Give target coordinates on the source, including constant and indexed maps."""
    return nodes.DomainMap(source, expression, target, False)


def coordinate_chart(
    x: nodes.AbstractExpression, target: nodes.Domain | None = None
) -> nodes.DomainMap:
    """Parametrise a named domain, or the image of x, on its reference topology."""
    shape = x.value_shape
    if len(shape) != 1 or not isinstance(shape[0], int):
        raise ValueError("chart coordinates require a vector of fixed length")

    source = x.domain
    if not isinstance(source, nodes.AbstractTopology):
        raise TypeError("coordinate domain must be a reference topology")

    if target is None:
        from .spaces import domain

        target = domain("image", source.dimension, shape[0])

    return nodes.DomainMap(source, x, target, True)


def pull_back(
    expression: nodes.AbstractExpression, map: nodes.DomainMap | nodes.Inclusion
) -> nodes.PullBack:
    """Read a field on the source of a map."""
    return nodes.PullBack(expression, map, ((), 0), False)


def compose(outer: nodes.DomainMap, inner: nodes.DomainMap | nodes.Inclusion) -> nodes.DomainMap:
    """Compose A → B and B → C in mathematical order, outer after inner."""
    if not isinstance(outer, nodes.DomainMap):
        raise TypeError("the outer map must supply a coordinate expression")

    if not isinstance(inner, nodes.Inclusion | nodes.DomainMap):
        raise TypeError("expected an inner map or cell inclusion")

    if inner.target != outer.source:
        raise ValueError("the inner target must match the outer source")

    return domain_map(inner.source, pull_back(outer.expression, inner), outer.target)


def induced_chart(cell: nodes.Inclusion, inclusion: nodes.DomainMap) -> nodes.DomainMap:
    """Compose the cell coordinates with a proper reference inclusion."""
    if inclusion.target != cell.source:
        raise ValueError("inclusion must target the parent reference cell")

    if not isinstance(inclusion.source, nodes.AbstractReferenceCell):
        raise TypeError("expected a reference cell as the source of the inclusion")

    if inclusion.source.dimension >= cell.source.dimension:
        raise ValueError("expected a proper subentity")

    if not isinstance(cell.target, nodes.DomainMap):
        raise TypeError("geometry requires a physical parent")

    return coordinate_chart(pull_back(cell_coordinates(cell), inclusion))


def physical_components(
    value: nodes.AbstractExpression,
    cell: nodes.Inclusion,
    inclusion: nodes.DomainMap,
    chart: nodes.DomainMap | None,
) -> nodes.PullBack:
    """Align restrictions from different parents on a common chart."""
    from .transformations import composition, push_forward

    induced = induced_chart(cell, inclusion)
    if chart is None:
        chart = induced
    elif induced.source != chart.source or ambient_domain(induced) != ambient_domain(chart):
        raise ValueError("interface sides must share reference and ambient domains")

    return push_forward(value, chart, composition)


def restrict(
    expression: nodes.AbstractExpression,
    cell: nodes.Inclusion,
    inclusion: nodes.DomainMap,
    *,
    chart: nodes.DomainMap | None = None,
) -> nodes.PullBack:
    """Read physical components on the induced chart or an aligned interface chart."""
    value = pull_back(pull_back(expression, cell), inclusion)
    return physical_components(value, cell, inclusion, chart)


def on_reference_cell(
    field: nodes.AbstractExpression, cell: nodes.Inclusion
) -> nodes.AbstractExpression:
    """Select a topology slot or identify a product with its reference cell."""
    from .calculus import coordinate

    assert isinstance(cell.target, nodes.DomainMap)
    K = cell.source
    if K.factors != () and field.domain == K.factors:
        return pull_back(field, domain_map(K, coordinate(K), K.factors))

    # A chart read still needs its slot to resolve the transformation law.
    match field:
        case nodes.PullBack(_, nodes.DomainMap(is_chart=True)):
            return pull_back(field, reference_topology(cell.target)[cell.slot])
        case _ if field.domain == K:
            return field
        case _:
            return pull_back(field, reference_topology(cell.target)[cell.slot])
