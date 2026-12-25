# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from dataclasses import dataclass

from . import nodes, types


@dataclass(frozen=True, slots=True)
class Subentity:
    """An oriented inclusion into a single cell, expanded before symbolic construction."""

    cell: nodes.CellMap
    inclusion: nodes.DomainMap
    reference_conormal: nodes.AbstractExpression | None = None

    def __post_init__(self) -> None:
        if self.inclusion.target != self.cell.source:
            raise ValueError("inclusion must target the parent reference cell")
        codimension = self.cell.source.dimension - self.reference.dimension
        if codimension < 1:
            raise ValueError("expected a proper subentity")
        if self.reference_conormal is not None and codimension != 1:
            raise ValueError("only facets have a reference conormal")

    @property
    def reference(self) -> nodes.AbstractReferenceCell:
        source = self.inclusion.source
        if not isinstance(source, nodes.AbstractReferenceCell):
            raise TypeError("expected a reference subentity")
        return source

    @property
    def parameterisation(self) -> nodes.PullBack:
        """Physical coordinates as a function of the subentity's reference point."""
        return nodes.PullBack(self.cell.parameterisation, self.inclusion)

    @property
    def chart(self) -> nodes.DomainMap:
        parent = self.cell.target
        if not isinstance(parent, nodes.Mesh):
            raise TypeError("subentity geometry requires a physical parent")
        return nodes.DomainMap(self.reference, self.parameterisation, parent.ambient_domain)

    @property
    def entry(self) -> tuple[nodes.CellMap, nodes.DomainMap]:
        """The cell and inclusion for one slot of a side map."""
        return self.cell, self.inclusion


def domain_map(
    source: nodes.CoordinateDomain | nodes.AbstractTopology | tuple[types.SpatialDomain, ...],
    parameterisation: nodes.AbstractExpression,
    target: types.Argument[nodes.CoordinateDomain],
) -> nodes.DomainMap:
    return nodes.DomainMap(source, parameterisation, target)


def pull_back(
    expression: nodes.AbstractExpression,
    map: nodes.DomainMap | nodes.CellMap | nodes.SideMap | Subentity,
) -> nodes.PullBack:
    """Read a field on the source of a map or on a reference subentity."""
    if isinstance(map, Subentity):
        return nodes.PullBack(nodes.PullBack(expression, map.cell), map.inclusion)
    return nodes.PullBack(expression, map)
