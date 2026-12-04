# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

"""Finite-element spaces backed by native Basix elements."""

from __future__ import annotations

from functools import cached_property
from itertools import accumulate
from math import prod
from typing import overload

import basix
from basix.finite_element import FiniteElement

from uflx.nodes import (
    AbstractFunctionSpace,
    AbstractTopology,
    CellMap,
    ConjugateSpace,
    MappedSpace,
    Mesh,
    ScalarType,
    TransformationLaw,
)

from ._elements import BuiltinElement, CustomElement, element_data
from .cells import BasixCell


def _dof_offsets(spaces):
    """Return each member's starting DOF offset followed by the total width."""
    return tuple(accumulate((space.num_dofs for space in spaces), initial=0))


def as_basix_space(space: object) -> BasixSpace | None:
    """Return the Basix reference space underlying a field's space, if any."""
    if isinstance(space, ConjugateSpace):
        space = space.space
    if isinstance(space, MappedSpace):
        space = space.reference_space
    return space if isinstance(space, BasixSpace) else None


class BasixSpace(AbstractFunctionSpace):
    """A Basix finite element on a reference cell, a mesh cell, or a topology."""

    identifier = "uflx_basix.BasixSpace"
    value_fields = index_fields = labels = binding_fields = scope = ()

    support: AbstractTopology | BasixCell | CellMap
    element_data: tuple[BuiltinElement | CustomElement, ...]
    _scalar_type: str
    block_shape: tuple[int, ...]

    argument_spaces = ()

    def _validate(self):
        if isinstance(self.support, CellMap) and not isinstance(self.support.parent, Mesh):
            raise ValueError("a cell-bound space requires a physical mesh cell")
        if not isinstance(self.domain, (BasixCell, AbstractTopology)):
            raise ValueError("expected a Basix reference cell or a topology")

        cells = (self.domain,) if isinstance(self.domain, BasixCell) else self.domain.cell_types
        if not cells or len(self.element_data) != len(cells):
            raise ValueError("supply one Basix element per cell slot")
        if any(n <= 0 for n in self.block_shape):
            raise ValueError("block shape extents must be positive")

        first = self.element(0)
        for K, E in zip(cells, self.elements, strict=True):
            if not isinstance(K, BasixCell) or K.cell_type != E.cell_type:
                raise ValueError("element cell type must match its domain cell")
            if self.block_shape and E.value_shape:
                raise ValueError("blocked spaces require a scalar base element")
            if E.value_shape != first.value_shape or E.map_type != first.map_type:
                raise ValueError("elements must have a common value shape and map type")

    def __getitem__(self, cell_slot: int) -> BasixSpace:
        """Return the reference-cell space and local DOF layout for a topology slot."""
        if not isinstance(self.support, AbstractTopology):
            raise TypeError("cell indexing requires a space on a topology")
        if type(cell_slot) is not int:
            raise TypeError("cell slot must be an integer")
        if not 0 <= cell_slot < len(self.element_data):
            raise IndexError("cell slot is outside the space")

        return BasixSpace(
            self.support.cell_types[cell_slot],
            (self.element_data[cell_slot],),
            self.scalar_type,
            self.block_shape,
        )

    def on_cell(self, cell: CellMap) -> BasixSpace:
        """Select this space's element on one physical cell."""
        if not isinstance(cell, CellMap) or not isinstance(cell.parent, Mesh):
            raise ValueError("expected a physical mesh cell")
        if self.cell is not None and self.cell != cell:
            raise ValueError("space is already restricted to a different cell")

        if self.domain == cell.topology:
            data = (self.element_data[cell.cell_slot],)
        elif self.domain == cell.reference_cell:
            data = self.element_data
        else:
            raise ValueError("cell does not belong to the space's domain")

        return BasixSpace(cell, data, self.scalar_type, self.block_shape)

    @property
    def cell(self) -> CellMap | None:
        return self.support if isinstance(self.support, CellMap) else None

    def element(self, j):
        return self.elements[j]

    @property
    def topology(self):
        return self.cell.topology if self.cell is not None else self.domain

    @cached_property
    def elements(self):
        return tuple(data.native for data in self.element_data)

    @property
    def block_size(self):
        return prod(self.block_shape)

    def _split_local_dof(self, local):
        """Return the native basis column and interleaved block component."""
        return divmod(local, self.block_size)

    @property
    def value_shape(self):
        return self.block_shape or tuple(self.element(0).value_shape)

    @property
    def law(self):
        # The transformation law of the map type of the element, as Basix names the six maps.
        match self.element(0).map_type:
            case basix.MapType.identity:
                return TransformationLaw((), 0)
            case basix.MapType.covariantPiola:
                return TransformationLaw(("covariant",), 0)
            case basix.MapType.contravariantPiola:
                return TransformationLaw(("contravariant",), 1)
            case basix.MapType.doubleCovariantPiola:
                return TransformationLaw(("covariant", "covariant"), 0)
            case basix.MapType.doubleContravariantPiola:
                return TransformationLaw(("contravariant", "contravariant"), 2)
            case basix.MapType.L2Piola:
                return TransformationLaw((), 1)
        raise ValueError(f"no transformation law for {self.element(0).map_type}")

    @cached_property
    def _cell_dof_ranges(self):
        # Packed cell-local coefficients. Vertex labels never identify field DOFs.
        rows, offset = [], 0
        for E in self.elements:
            size = E.dim * self.block_size
            rows.append(range(offset, offset + size))
            offset += size

        return tuple(rows)

    @cached_property
    def cell_dofs(self):
        return tuple(tuple(row) for row in self._cell_dof_ranges)

    @property
    def num_dofs(self):
        return self._cell_dof_ranges[-1].stop

    @property
    def domain(self):
        return self.support.reference_cell if isinstance(self.support, CellMap) else self.support

    @property
    def scalar_type(self):
        return self._scalar_type


@overload
def function_space(
    domain: AbstractTopology,
    *elements: FiniteElement,
    shape: tuple[int, ...] = (),
    scalar_type=ScalarType.real,
) -> BasixSpace: ...


@overload
def function_space(
    domain: Mesh,
    *elements: FiniteElement,
    shape: tuple[int, ...] = (),
    scalar_type=ScalarType.real,
) -> MappedSpace: ...


def function_space(
    domain: AbstractTopology | Mesh,
    *elements: FiniteElement,
    shape: tuple[int, ...] = (),
    scalar_type=ScalarType.real,
) -> BasixSpace | MappedSpace:
    """Declare a space on a topology or a physical mesh.

    Supply exactly one element per topology slot, in slot order.
    """
    support = domain.topology if isinstance(domain, Mesh) else domain
    if not isinstance(support, AbstractTopology):
        raise TypeError("expected a topology or mesh; use V[i] or V.on_cell(mesh[i]) for a cell")

    data = tuple(element_data(element) for element in elements)
    reference = BasixSpace(support, data, scalar_type, tuple(shape))

    if isinstance(domain, Mesh):
        if any(e.interpolation_nderivs for e in reference.elements):
            raise NotImplementedError("physical spaces with derivative DOFs are not implemented")
        return MappedSpace(reference, domain, reference.law)
    return reference
