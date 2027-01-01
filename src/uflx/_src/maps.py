# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

from . import nodes, types
from .domains import domain
from .forms import compose
from .nodes.domains import parametrisation_source
from .transformations import composition


@dataclass(frozen=True, slots=True)
class Parametrisation:
    """Group the cells of a physical domain for selection or iteration."""

    expression: nodes.AbstractExpression
    target: nodes.Domain

    @property
    def source(self) -> nodes.AbstractReferenceCell | nodes.DisjointUnion:
        return parametrisation_source(self.expression, self.target)

    def __getitem__(self, slot: int) -> nodes.Inclusion:
        return cell_map(self.target, slot, self.expression)

    def __iter__(self) -> Iterator[nodes.Inclusion]:
        for slot in range(len(self.source.cell_types)):
            yield self[slot]


def parametrisation(
    x: nodes.AbstractExpression, target: nodes.Domain | None = None
) -> Parametrisation:
    """Group a coordinate field and its physical target outside the graph."""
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

    _ = parametrisation_source(x, target)
    return Parametrisation(x, target)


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

    return nodes.PullBack(expression, domain, law)


def pull_back(expression: nodes.AbstractExpression, cell: nodes.Inclusion) -> nodes.PullBack:
    """Read a field on a selected cell, preserving its components."""
    if not isinstance(cell, nodes.Inclusion):
        raise TypeError("expected a cell inclusion")

    return nodes.PullBack(expression, cell, composition)


def induced_coordinates(
    cell: nodes.Inclusion, inclusion: nodes.AbstractExpression
) -> nodes.AbstractExpression:
    """Compose the cell coordinates with a proper reference inclusion."""
    if not isinstance(inclusion.domain, nodes.AbstractReferenceCell):
        raise TypeError("expected a reference cell as the source of the inclusion")

    if inclusion.domain.dimension >= cell.source.dimension:
        raise ValueError("expected a proper subentity")

    if not isinstance(cell.target, nodes.Domain):
        raise TypeError("geometry requires a physical parent")

    return compose(cell_coordinates(cell), inclusion)


def induced_map(cell: nodes.Inclusion, inclusion: nodes.AbstractExpression) -> Parametrisation:
    """Use the image of a reference subentity as an integration domain."""
    return parametrisation(induced_coordinates(cell, inclusion))


def physical_components(
    value: nodes.AbstractExpression,
    cell: nodes.Inclusion,
    inclusion: nodes.AbstractExpression,
    domain: nodes.Domain | None,
) -> nodes.PullBack:
    """Align restrictions from different parents on a common domain."""
    if domain is None:
        domain = induced_map(cell, inclusion).target
    elif (
        not isinstance(cell.target, nodes.Domain)
        or not isinstance(inclusion.domain, nodes.AbstractReferenceCell)
        or inclusion.domain.dimension >= cell.source.dimension
        or domain.dimension != inclusion.domain.dimension
        or cell.target.ambient != domain.ambient
    ):
        raise ValueError("interface sides must share reference and ambient domains")

    return transport(value, domain, composition)


def restrict(
    expression: nodes.AbstractExpression,
    cell: nodes.Inclusion,
    inclusion: nodes.AbstractExpression,
    *,
    domain: nodes.Domain | None = None,
) -> nodes.PullBack:
    """Read physical components on the induced domain or an aligned interface domain."""
    value = compose(pull_back(expression, cell), inclusion)
    return physical_components(value, cell, inclusion, domain)


def on_reference_cell(
    field: nodes.AbstractExpression, cell: nodes.Inclusion
) -> nodes.AbstractExpression:
    """Select a topology slot or identify a product with its reference cell."""
    from .calculus import coordinate

    K = cell.source
    if K.factors != () and field.domain == K.factors:
        return compose(field, coordinate(K))

    # A field already local to one cell of a larger topology needs no selection.
    if field.domain == K and cell.topology != K:
        return field

    return pull_back(field, cell.topology[cell.slot])
