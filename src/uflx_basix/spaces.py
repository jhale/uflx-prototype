# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

"""Finite-element spaces backed by native Basix elements."""

from __future__ import annotations

from functools import cached_property
from itertools import accumulate
from typing import overload

import basix
from basix.finite_element import FiniteElement

from uflx import nodes, protocols, types
from uflx.forms import tensor_product as tensor_product
from uflx.nodes import unconjugated_space

from ._elements import BuiltinElement, CustomElement, element_data
from .cells import BasixCell


def _dof_offsets(spaces):
    """Return each member's starting DOF offset followed by the total width."""
    return tuple(accumulate((space.num_dofs for space in spaces), initial=0))


def as_basix_space(space: nodes.AbstractSpace) -> BasixSpace | None:
    """Return the Basix reference space underlying a field's space, if any."""
    space = unconjugated_space(space)
    if isinstance(space, protocols.MappedFunctionSpace):
        return as_basix_space(space.reference_space)
    return space if isinstance(space, BasixSpace) else None


class BasixSpace(nodes.AbstractSpace):
    """A Basix finite element on a reference cell or a topology."""

    identifier = "uflx_basix.BasixSpace"

    _domain: nodes.AbstractTopology | BasixCell
    element_data: tuple[BuiltinElement | CustomElement, ...]
    _scalar_type: types.NumericalScalarType

    argument_spaces = ()

    def _validate(self):
        if self.scalar_type not in ("real", "complex"):
            raise ValueError("numerical operand required")
        cells = (self.domain,) if isinstance(self.domain, BasixCell) else self.domain.cell_types
        if not cells or len(self.element_data) != len(cells):
            raise ValueError("supply one Basix element per cell slot")
        first = self.element(0)
        for K, E in zip(cells, self.elements, strict=True):
            if not isinstance(K, BasixCell) or K.cell_type != E.cell_type:
                raise ValueError("element cell type must match its domain cell")
            if E.value_shape != first.value_shape or E.map_type != first.map_type:
                raise ValueError("elements must have a common value shape and map type")

    def __getitem__(self, cell_slot: int) -> BasixSpace:
        """Return the reference-cell space and local DOF layout for a topology slot."""
        if not isinstance(self.domain, nodes.AbstractTopology):
            raise TypeError("cell indexing requires a space on a topology")
        if type(cell_slot) is not int:
            raise TypeError("cell slot must be an integer")
        if not 0 <= cell_slot < len(self.element_data):
            raise IndexError("cell slot is outside the space")

        return type(self)(
            self.domain.cell_types[cell_slot],
            (self.element_data[cell_slot],),
            self.scalar_type,
        )

    def element(self, j):
        return self.elements[j]

    @cached_property
    def elements(self):
        return tuple(data.native for data in self.element_data)

    @property
    def value_shape(self):
        return tuple(self.element(0).value_shape)

    @property
    def law(self):
        # The transformation law of the map type of the element, as Basix names the six maps.
        match self.element(0).map_type:
            case basix.MapType.identity:
                return nodes.TransformationLaw((), 0)
            case basix.MapType.covariantPiola:
                return nodes.TransformationLaw(("covariant",), 0)
            case basix.MapType.contravariantPiola:
                return nodes.TransformationLaw(("contravariant",), 1)
            case basix.MapType.doubleCovariantPiola:
                return nodes.TransformationLaw(("covariant", "covariant"), 0)
            case basix.MapType.doubleContravariantPiola:
                return nodes.TransformationLaw(("contravariant", "contravariant"), 2)
            case basix.MapType.L2Piola:
                return nodes.TransformationLaw((), 1)
        raise ValueError(f"no transformation law for {self.element(0).map_type}")

    @cached_property
    def cell_dofs(self) -> tuple[range, ...]:
        # Packed cell-local coefficients. Vertex labels never identify field DOFs.
        rows, offset = [], 0
        for E in self.elements:
            size = E.dim
            rows.append(range(offset, offset + size))
            offset += size

        return tuple(rows)

    @property
    def num_dofs(self):
        return self.cell_dofs[-1].stop

    @property
    def domain(self) -> nodes.AbstractTopology | BasixCell:
        return self._domain

    @property
    def scalar_type(self) -> types.NumericalScalarType:
        return self._scalar_type


def element_and_value(space):
    """Separate a native basis and an optional independent value factor."""
    space = unconjugated_space(space)
    if isinstance(space, protocols.MappedFunctionSpace):
        space = unconjugated_space(space.reference_space)
    match space:
        case nodes.TensorProductSpace(
            factors=(BasixSpace() as base, nodes.ValueSpace() as value)
        ) if not base.value_shape:
            return base, value
    return as_basix_space(space), None


@overload
def function_space(
    domain: BasixCell | nodes.AbstractTopology,
    *elements: FiniteElement,
    scalar_type: types.NumericalScalarType = types.ScalarType.real,
) -> BasixSpace: ...


@overload
def function_space(
    domain: nodes.Mesh,
    *elements: FiniteElement,
    scalar_type: types.NumericalScalarType = types.ScalarType.real,
) -> nodes.MappedSpace: ...


def function_space(
    domain: BasixCell | nodes.AbstractTopology | nodes.Mesh,
    *elements: FiniteElement,
    scalar_type: types.NumericalScalarType = types.ScalarType.real,
) -> BasixSpace | nodes.MappedSpace:
    """Declare a space on a reference cell, topology or physical mesh.

    Supply one element for a reference cell, or one per topology slot in slot order.
    Each element supplies its native value shape.
    """
    if isinstance(domain, nodes.Mesh):
        reference = function_space(domain.topology, *elements, scalar_type=scalar_type)
        if any(e.interpolation_nderivs for e in reference.elements):
            raise NotImplementedError("physical spaces with derivative DOFs are not implemented")
        return nodes.MappedSpace(reference, domain, reference.law)

    data = tuple(element_data(element) for element in elements)
    return BasixSpace(domain, data, scalar_type)
