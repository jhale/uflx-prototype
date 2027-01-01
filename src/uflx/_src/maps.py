# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from . import nodes, types
from .domains import domain
from .nodes.domains import is_coordinate_target, is_spatial_domain
from .nodes.maps import Coordinates
from .transformations import composition


def parametrisation(x: nodes.AbstractExpression, target: nodes.Domain | None = None) -> Coordinates:
    """Group a coordinate field and its physical target outside the graph."""
    from .nodes.domains import parametrisation_source
    from .spaces import euclidean_space

    if target is None:
        if len(x.value_shape) != 1 or not isinstance(x.value_shape[0], int):
            raise ValueError("domain coordinates require a vector of fixed length")

        source = x.domain
        if not isinstance(source, nodes.AbstractReferenceCell | nodes.DisjointUnion):
            raise TypeError("coordinate domain must be a reference topology")

        target = domain("image", source.dimension, euclidean_space(x.value_shape[0]))

    if not isinstance(target, nodes.Domain):
        raise TypeError("a parametrisation requires a named domain")

    return Coordinates(parametrisation_source(x, target), x, target)


def cell_map(
    target: nodes.AbstractReferenceCell | nodes.DisjointUnion | nodes.Domain,
    slot: int,
    coordinates: nodes.AbstractExpression | tuple[()] = (),
) -> nodes.Inclusion:
    """Select one reference cell or specify its placement in a physical domain."""
    return nodes.Inclusion(target, slot, coordinates)


def cell_coordinates(cell: nodes.Inclusion) -> nodes.AbstractExpression:
    """Restrict the coordinate field to the selected reference cell."""
    x = cell.coordinates
    if not isinstance(x, nodes.AbstractExpression):
        raise TypeError("cell coordinates require a parametrised domain")

    if cell.topology == cell.source:
        return x

    return pull_back(x, cell.topology[cell.slot])


def transport(
    expression: nodes.AbstractExpression,
    domain: nodes.Domain,
    law: types.TransformationLaw,
) -> nodes.PullBack:
    """Define a physical field by its reference components and transformation law.

    Reading the field on a cell supplies the Jacobian for the component
    transformation. With the composition law the components are unchanged.
    """
    if not isinstance(domain, nodes.Domain):
        raise TypeError("Expected a physical domain")

    return nodes.PullBack(expression, domain, law, ())


def pull_back(
    expression: nodes.AbstractExpression,
    map: nodes.AbstractExpression | Coordinates | nodes.Inclusion,
    *,
    source: types.FieldDomain | None = None,
    target: types.FieldDomain | None = None,
) -> nodes.PullBack:
    """Read a field along coordinates or a cell inclusion, preserving its components."""
    if isinstance(map, nodes.AbstractExpression):
        from .spaces import euclidean_space

        if source is None:
            source = map.domain if map.domain is not None else euclidean_space(0)

        if target is None:
            target = expression.domain

        if not is_coordinate_target(target):
            raise ValueError("expected a coordinate target for the field")

        if not (
            isinstance(source, nodes.DisjointUnion)
            or nodes.is_coordinate_domain(source)
            or (is_spatial_domain(source) and isinstance(source, tuple))
        ):
            raise TypeError("expected a coordinate domain as source")

        return nodes.PullBack(expression, map, composition, (source, target))

    if source is not None or target is not None:
        raise TypeError("source and target apply only to coordinate expressions")

    if isinstance(map, Coordinates):
        return nodes.PullBack(expression, map.expression, composition, (map.source, map.target))

    if not isinstance(map, nodes.Inclusion):
        raise TypeError("Expected a coordinate map or cell inclusion")

    return nodes.PullBack(expression, map, composition, ())


def compose(outer: Coordinates, inner: Coordinates | nodes.Inclusion) -> Coordinates:
    """Compose A → B and B → C in mathematical order, outer after inner."""
    if not isinstance(outer, Coordinates):
        raise TypeError("the outer map must supply a coordinate expression")

    if not isinstance(inner, nodes.Inclusion | Coordinates):
        raise TypeError("expected an inner map or cell inclusion")

    if inner.target != outer.source:
        raise ValueError("the inner target must match the outer source")

    return Coordinates(inner.source, pull_back(outer.expression, inner), outer.target)


def induced_coordinates(cell: nodes.Inclusion, inclusion: Coordinates) -> nodes.AbstractExpression:
    """Compose the cell coordinates with a proper reference inclusion."""
    if inclusion.target != cell.source:
        raise ValueError("inclusion must target the parent reference cell")

    if not isinstance(inclusion.source, nodes.AbstractReferenceCell):
        raise TypeError("expected a reference cell as the source of the inclusion")

    if inclusion.source.dimension >= cell.source.dimension:
        raise ValueError("expected a proper subentity")

    if not isinstance(cell.target, nodes.Domain):
        raise TypeError("geometry requires a physical parent")

    return pull_back(cell_coordinates(cell), inclusion)


def induced_map(cell: nodes.Inclusion, inclusion: Coordinates) -> Coordinates:
    """Use the image of a reference subentity as an integration domain."""
    return parametrisation(induced_coordinates(cell, inclusion))


def physical_components(
    value: nodes.AbstractExpression,
    cell: nodes.Inclusion,
    inclusion: Coordinates,
    domain: nodes.Domain | None,
) -> nodes.PullBack:
    """Align restrictions from different parents on a common domain."""
    if domain is None:
        target = induced_map(cell, inclusion).target
        assert isinstance(target, nodes.Domain)
        domain = target
    elif (
        not isinstance(cell.target, nodes.Domain)
        or inclusion.target != cell.source
        or not isinstance(inclusion.source, nodes.AbstractReferenceCell)
        or inclusion.source.dimension >= cell.source.dimension
        or domain.dimension != inclusion.source.dimension
        or cell.target.ambient != domain.ambient
    ):
        raise ValueError("interface sides must share reference and ambient domains")

    return transport(value, domain, composition)


def restrict(
    expression: nodes.AbstractExpression,
    cell: nodes.Inclusion,
    inclusion: Coordinates,
    *,
    domain: nodes.Domain | None = None,
) -> nodes.PullBack:
    """Read physical components on the induced domain or an aligned interface domain."""
    value = pull_back(pull_back(expression, cell), inclusion)
    return physical_components(value, cell, inclusion, domain)


def on_reference_cell(
    field: nodes.AbstractExpression, cell: nodes.Inclusion
) -> nodes.AbstractExpression:
    """Select a topology slot or identify a product with its reference cell."""
    from .calculus import coordinate

    K = cell.source
    if K.factors != () and field.domain == K.factors:
        return pull_back(field, coordinate(K))

    # A field already local to one cell of a larger topology needs no selection.
    if field.domain == K and cell.topology != K:
        return field

    return pull_back(field, cell.topology[cell.slot])
