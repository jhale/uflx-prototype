# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeVar

from . import nodes, types


@dataclass(frozen=True, slots=True)
class Subentity:
    """An oriented inclusion into a single cell, expanded before symbolic construction."""

    cell: nodes.CellMap
    inclusion: nodes.DomainMap
    reference_conormal: nodes.AbstractExpression | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.cell, nodes.CellMap) or not isinstance(
            self.inclusion, nodes.DomainMap
        ):
            raise TypeError("expected a cell and its reference inclusion")
        if self.inclusion.target != self.cell.source:
            raise ValueError("inclusion must target the parent reference cell")
        codimension = self.cell.source.dimension - self.reference.dimension
        if codimension < 1:
            raise ValueError("expected a proper subentity")
        m = self.reference_conormal
        if m is not None:
            if codimension != 1:
                raise ValueError("only facets have a reference conormal")
            if m.domain not in (None, self.reference):
                raise ValueError("reference conormal has the wrong domain")
            if m.value_shape != (self.cell.source.dimension,):
                raise ValueError("reference conormal has the wrong shape")
            if m.scalar_type != types.ScalarType.real or m.argument_spaces != ():
                raise ValueError("reference conormal must be a real field without arguments")
            if m.free_indices != ():
                raise ValueError("reference conormal must have no free indices")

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
    def ambient_domain(self) -> nodes.CoordinateDomain:
        parent = self.cell.target
        if not isinstance(parent, nodes.Mesh):
            raise TypeError("subentity geometry requires a physical parent")
        return parent.ambient_domain

    @property
    def chart(self) -> nodes.DomainMap:
        return nodes.DomainMap(self.reference, self.parameterisation, self.ambient_domain)


_D = TypeVar("_D", bound=types.FieldDomain)


def as_domain(domain: _D | Subentity) -> _D | nodes.Mesh:
    """Return the physical mesh of a subentity, leaving ordinary domains unchanged."""
    if isinstance(domain, Subentity):
        return nodes.Mesh(domain.parameterisation, domain.ambient_domain)
    return domain


def domain_map(
    source: nodes.CoordinateDomain | nodes.AbstractTopology | tuple[types.SpatialDomain, ...],
    parameterisation: nodes.AbstractExpression,
    target: types.Argument[nodes.CoordinateDomain],
) -> nodes.DomainMap:
    return nodes.DomainMap(source, parameterisation, target)


def pull_back(
    expression: nodes.AbstractExpression,
    map: nodes.DomainMap | nodes.CellMap | Subentity,
) -> nodes.PullBack:
    """Read a field on the source of a map or on a reference subentity."""
    if isinstance(map, Subentity):
        return nodes.PullBack(nodes.PullBack(expression, map.cell), map.inclusion)
    return nodes.PullBack(expression, map)


def restrict(expression: nodes.AbstractExpression, entity: Subentity) -> nodes.PushForward:
    """Read a parent field on a physical subentity, preserving its physical components.

    Use pull_back(u, entity) for values on the reference cell. Differentiate
    restrict(u, entity) on entity for the intrinsic gradient of the trace.
    """
    return nodes.PushForward(
        pull_back(expression, entity), as_domain(entity), nodes.TransformationLaw((), 0)
    )
