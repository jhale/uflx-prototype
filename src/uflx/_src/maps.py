# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeAlias, TypeIs, TypeVar, overload

from . import nodes, types


def cell_map(target: nodes.AbstractTopology | nodes.Mesh, cell_slot: int) -> nodes.CellMap:
    return nodes.CellMap(target, cell_slot)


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

            if m.scalar_type != "real" or m.argument_spaces != ():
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
        return pull_back(self.cell.parameterisation, self.inclusion)

    @property
    def ambient_domain(self) -> nodes.CoordinateDomain:
        parent = self.cell.target
        if not isinstance(parent, nodes.Mesh):
            raise TypeError("subentity geometry requires a physical parent")

        return parent.ambient_domain


Interface: TypeAlias = tuple[Subentity, ...]
_D = TypeVar("_D", bound=types.FieldDomain)


def _is_interface(value: types.FieldDomain | Subentity | Interface) -> TypeIs[Interface]:
    if not isinstance(value, tuple):
        return False

    if len(value) == 0:
        raise ValueError("expected a nonempty interface or product domain")

    if all(isinstance(s, Subentity) for s in value):
        return True

    if any(isinstance(s, Subentity) for s in value):
        raise TypeError("expected only subentities in an interface")

    return False


def as_domain(domain: _D | Subentity | Interface) -> _D | nodes.Mesh:
    """Resolve physical selections, leaving ordinary domains and products unchanged.

    A tuple of subentities describes one interface. The first side supplies its
    coordinates and measure. The caller aligns the sides' reference points.
    """
    from .meshes import create_mesh

    if _is_interface(domain):
        first = domain[0]
        for side in domain[1:]:
            if side.reference != first.reference or side.ambient_domain != first.ambient_domain:
                raise ValueError("interface sides must share reference and ambient domains")

        domain = first

    if isinstance(domain, Subentity):
        return create_mesh(domain.parameterisation, domain.ambient_domain)

    return domain


def domain_map(
    source: nodes.CoordinateDomain | nodes.AbstractTopology | tuple[types.SpatialDomain, ...],
    parameterisation: nodes.AbstractExpression,
    target: types.Argument[nodes.CoordinateDomain],
) -> nodes.DomainMap:
    return nodes.DomainMap(source, parameterisation, target)


def pull_back(
    expression: nodes.AbstractExpression,
    map: types.Map | Subentity,
) -> nodes.PullBack:
    """Read a field on the source of a map or on a reference subentity."""
    if isinstance(map, Subentity):
        return nodes.PullBack(nodes.PullBack(expression, map.cell), map.inclusion)

    return nodes.PullBack(expression, map)


def physical_components(value: nodes.AbstractExpression, mesh: nodes.Mesh) -> nodes.PushForward:
    """Place existing physical components on a common parameterised mesh."""
    from .meshes import push_forward, transformation_law

    return push_forward(value, mesh, transformation_law((), 0))


@overload
def restrict(expression: nodes.AbstractExpression, entity: Subentity) -> nodes.PushForward: ...


@overload
def restrict(
    expression: nodes.AbstractExpression | tuple[nodes.AbstractExpression, ...], entity: Interface
) -> tuple[nodes.PushForward, ...]: ...


def restrict(
    expression: nodes.AbstractExpression | tuple[nodes.AbstractExpression, ...],
    entity: Subentity | Interface,
) -> nodes.PushForward | tuple[nodes.PushForward, ...]:
    """Read parent fields on the physical interface in side order.

    Pair a tuple of fields with the sides, or read one field on all sides of
    a shared parent. Each trace retains the field's physical components.
    """
    if isinstance(entity, tuple):
        mesh = as_domain(entity)
        fields = expression if isinstance(expression, tuple) else (expression,) * len(entity)

        return tuple(
            physical_components(pull_back(u, side), mesh)
            for u, side in zip(fields, entity, strict=True)
        )

    if isinstance(expression, tuple):
        raise TypeError("a single subentity requires one field")

    return physical_components(pull_back(expression, entity), as_domain(entity))
