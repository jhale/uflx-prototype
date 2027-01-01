# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from . import nodes, types
from .domains import parametrised_domain
from .nodes.domains import is_coordinate_target, is_spatial_domain
from .nodes.maps import Coordinates
from .transformations import composition


def cell_map(
    target: nodes.AbstractReferenceCell | nodes.DisjointUnion | nodes.Domain,
    slot: int,
    coordinates: nodes.AbstractExpression | tuple[()] = (),
) -> nodes.Inclusion:
    """Select one reference cell or specify its placement in a physical domain."""
    return nodes.Inclusion(target, slot, coordinates)


def cell_coordinates(cell: nodes.Inclusion) -> nodes.AbstractExpression:
    """Restrict the coordinate field to the selected reference cell."""
    if not isinstance(cell.target, nodes.Domain):
        raise TypeError("cell coordinates require a parametrised domain")

    x = cell.coordinates if cell.coordinates != () else cell.target.coordinates
    if not isinstance(x, nodes.AbstractExpression):
        raise TypeError("cell coordinates require a parametrised domain")

    if cell.topology == cell.source:
        return x

    return pull_back(x, cell.topology[cell.slot])


def inverse(domain: nodes.Domain) -> nodes.InverseMap:
    """Refer to the local inverse of a parametrisation, without solving for a point.

    A named domain can acquire its parametrisation later by substitution.
    """
    return nodes.InverseMap(domain)


def pull_back(
    expression: nodes.AbstractExpression,
    map: nodes.AbstractExpression | Coordinates | nodes.Inclusion | nodes.InverseMap,
    law: types.TransformationLaw = composition,
    *,
    source: types.FieldDomain | None = None,
    target: types.FieldDomain | None = None,
) -> nodes.PullBack:
    """Read a field along a map, preserving components under ordinary composition.

    Along an inverse parametrisation the law specifies how to transform
    reference components when the physical cell is selected.
    """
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

        return nodes.PullBack(expression, map, law, (source, target))

    if source is not None or target is not None:
        raise TypeError("source and target apply only to coordinate expressions")

    if isinstance(map, Coordinates):
        return nodes.PullBack(expression, map.expression, law, (map.source, map.target))

    return nodes.PullBack(expression, map, law, ())


def compose(outer: Coordinates | nodes.Domain, inner: Coordinates | nodes.Inclusion) -> Coordinates:
    """Compose A → B and B → C in mathematical order, outer after inner."""
    if not isinstance(outer, Coordinates | nodes.Domain):
        raise TypeError("the outer map must supply a coordinate expression")

    if not isinstance(inner, nodes.Inclusion | Coordinates):
        raise TypeError("expected an inner map or cell inclusion")

    if inner.target != outer.source:
        raise ValueError("the inner target must match the outer source")

    if isinstance(outer, nodes.Domain):
        assert isinstance(outer.coordinates, nodes.AbstractExpression)
        return Coordinates(inner.source, pull_back(outer.coordinates, inner), outer.unparametrised)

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


def induced_domain(cell: nodes.Inclusion, inclusion: Coordinates) -> nodes.Domain:
    """Use the image of a reference subentity as an integration domain."""
    return parametrised_domain(induced_coordinates(cell, inclusion))


def physical_components(
    value: nodes.AbstractExpression,
    cell: nodes.Inclusion,
    inclusion: Coordinates,
    domain: nodes.Domain | None,
) -> nodes.PullBack:
    """Align restrictions from different parents on a common domain."""
    if domain is None:
        domain = induced_domain(cell, inclusion)
    elif (
        not isinstance(cell.target, nodes.Domain)
        or inclusion.target != cell.source
        or not isinstance(inclusion.source, nodes.AbstractReferenceCell)
        or inclusion.source.dimension >= cell.source.dimension
        or domain.dimension != inclusion.source.dimension
        or (nodes.is_parametrised(domain) and domain.source != inclusion.source)
        or cell.target.ambient != domain.ambient
    ):
        raise ValueError("interface sides must share reference and ambient domains")

    return pull_back(value, inverse(domain), composition)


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
