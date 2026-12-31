# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from . import nodes, types
from .nodes.domains import ambient_domain
from .transformations import composition, push_forward


def disjoint_union(
    *cells: nodes.AbstractReferenceCell,
) -> nodes.AbstractReferenceCell | nodes.DisjointUnion:
    """Join reference cells in order, keeping repeated copies distinct.

    All cells must have the same dimension. A single cell represents itself.
    For T = disjoint_union(K, K), the inclusions T[0] and T[1] select the
    two copies. Their vertices and facet orientations are independent.
    """
    if len(cells) == 0:
        raise ValueError("expected at least one cell")

    if len(cells) == 1:
        if not isinstance(cells[0], nodes.AbstractReferenceCell):
            raise TypeError("expected a reference cell")

        return cells[0]

    return nodes.DisjointUnion(cells)


def cell_map(
    target: nodes.AbstractReferenceCell | nodes.DisjointUnion | nodes.ParametrisedDomain, slot: int
) -> nodes.Inclusion:
    """Select one fixed cell of a topology or parametrised domain."""
    return nodes.Inclusion(target, slot)


def cell_coordinates(cell: nodes.Inclusion) -> nodes.AbstractExpression:
    """Restrict the coordinate field to the selected reference cell."""
    domain = cell.target
    if not isinstance(domain, nodes.ParametrisedDomain):
        raise TypeError("cell coordinates require a parametrised domain")

    if domain.source == cell.source:
        return domain.expression

    return pull_back(domain.expression, domain.source[cell.slot])


def domain_map(
    source: nodes.CoordinateDomain | nodes.DisjointUnion | tuple[types.SpatialDomain, ...],
    expression: nodes.AbstractExpression,
    target: types.Argument[nodes.CoordinateDomain] | nodes.Domain,
) -> nodes.DomainMap:
    """Give target coordinates on the source, including constant and indexed maps."""
    return nodes.DomainMap(source, expression, target)


def parametrised_domain(
    x: nodes.AbstractExpression, target: nodes.Domain | None = None
) -> nodes.ParametrisedDomain:
    """Parametrise a named domain or use the image of x as the physical domain.

    The coordinate field must be regular on each cell. UFLx checks the
    dimensions symbolically and assumes full rank of the cell Jacobian.
    """
    shape = x.value_shape
    if len(shape) != 1 or not isinstance(shape[0], int):
        raise ValueError("domain coordinates require a vector of fixed length")

    source = x.domain
    if not isinstance(source, nodes.AbstractReferenceCell | nodes.DisjointUnion):
        raise TypeError("coordinate domain must be a reference topology")

    if target is None:
        from .spaces import domain

        target = domain("image", source.dimension, shape[0])

    return nodes.ParametrisedDomain(x, target)


def pull_back(
    expression: nodes.AbstractExpression,
    map: nodes.DomainMap | nodes.Inclusion | nodes.ParametrisedDomain,
) -> nodes.PullBack | nodes.ReferenceValue:
    """Compose a field with a map, retaining its physical components.

    For a parametrised domain, read the field on its reference topology.
    A domain map supplies evaluation points and an inclusion selects a cell.
    """
    if isinstance(map, nodes.ParametrisedDomain):
        return nodes.ReferenceValue(expression, map, composition)

    return nodes.PullBack(expression, map)


def compose(
    outer: nodes.DomainMap | nodes.ParametrisedDomain, inner: nodes.DomainMap | nodes.Inclusion
) -> nodes.DomainMap:
    """Compose A → B and B → C in mathematical order, outer after inner."""
    if not isinstance(outer, nodes.DomainMap | nodes.ParametrisedDomain):
        raise TypeError("the outer map must supply a coordinate expression")

    if not isinstance(inner, nodes.Inclusion | nodes.DomainMap):
        raise TypeError("expected an inner map or cell inclusion")

    if inner.target != outer.source:
        raise ValueError("the inner target must match the outer source")

    return domain_map(inner.source, pull_back(outer.expression, inner), outer.target)


def induced_domain(cell: nodes.Inclusion, inclusion: nodes.DomainMap) -> nodes.ParametrisedDomain:
    """Compose the cell coordinates with a proper reference inclusion."""
    if inclusion.target != cell.source:
        raise ValueError("inclusion must target the parent reference cell")

    if not isinstance(inclusion.source, nodes.AbstractReferenceCell):
        raise TypeError("expected a reference cell as the source of the inclusion")

    if inclusion.source.dimension >= cell.source.dimension:
        raise ValueError("expected a proper subentity")

    if not isinstance(cell.target, nodes.ParametrisedDomain):
        raise TypeError("geometry requires a physical parent")

    return parametrised_domain(pull_back(cell_coordinates(cell), inclusion))


def physical_components(
    value: nodes.AbstractExpression,
    cell: nodes.Inclusion,
    inclusion: nodes.DomainMap,
    domain: nodes.ParametrisedDomain | None,
) -> nodes.PushForward:
    """Align restrictions from different parents on a common domain."""
    induced = induced_domain(cell, inclusion)
    if domain is None:
        domain = induced
    elif induced.source != domain.source or ambient_domain(induced) != ambient_domain(domain):
        raise ValueError("interface sides must share reference and ambient domains")

    return push_forward(value, domain, composition)


def restrict(
    expression: nodes.AbstractExpression,
    cell: nodes.Inclusion,
    inclusion: nodes.DomainMap,
    *,
    domain: nodes.ParametrisedDomain | None = None,
) -> nodes.PushForward:
    """Read physical components on the induced domain or an aligned interface domain."""
    value = pull_back(pull_back(expression, cell), inclusion)
    return physical_components(value, cell, inclusion, domain)


def on_reference_cell(
    field: nodes.AbstractExpression, cell: nodes.Inclusion
) -> nodes.AbstractExpression:
    """Select a topology slot or identify a product with its reference cell."""
    from .calculus import coordinate

    assert isinstance(cell.target, nodes.ParametrisedDomain)
    K = cell.source
    if K.factors != () and field.domain == K.factors:
        return pull_back(field, domain_map(K, coordinate(K), K.factors))

    # A field already local to one cell of a larger topology needs no selection.
    # On a single-cell domain, retain the slot until any mapped fields are resolved.
    if field.domain == K and cell.target.source != K:
        return field

    return pull_back(field, cell.target.source[cell.slot])
