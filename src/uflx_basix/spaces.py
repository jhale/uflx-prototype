# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

"""Finite-element spaces backed by native Basix elements."""

from __future__ import annotations

from functools import cached_property
from typing import overload

import basix
from basix.finite_element import FiniteElement

from uflx import extension, nodes, types
from uflx._src.extension import as_domain
from uflx.forms import mapped_space
from uflx.geometry import Interface, Subentity, mapped_shape, transformation_law

from ._elements import BuiltinElement, CustomElement, element_data
from ._layout import reference_space, split_value
from .cells import BasixCell, cell


def as_basix_space(space: nodes.AbstractSpace) -> BasixSpace | None:
    """Return the Basix reference space underlying a field's space, if any."""
    space = reference_space(space)
    return space if isinstance(space, BasixSpace) else None


class BasixSpace(extension.AbstractSpace):
    """A Basix finite element on a named domain or reference topology."""

    identifier = "uflx_basix.BasixSpace"

    _domain: nodes.AbstractTopology | nodes.Domain
    element_data: tuple[BuiltinElement | CustomElement, ...]
    _scalar_type: types.NumericalScalarType

    argument_spaces = ()

    def _validate(self):
        if self.scalar_type not in ("real", "complex"):
            raise ValueError("numerical operand required")

        if isinstance(self.domain, nodes.Domain):
            if len(self.element_data) != 1:
                raise ValueError("Supply one element for a named domain")

            if cell(self.elements[0].cell_type).dimension != self.domain.dimension:
                raise ValueError("Element dimension does not match the domain")

            _ = self.value_shape
            return

        cells = self.domain.cell_types
        if not cells or len(self.element_data) != len(cells):
            raise ValueError("supply one Basix element per cell slot")

        first = self.elements[0]
        for K, E in zip(cells, self.elements, strict=True):
            if not isinstance(K, BasixCell) or K.cell_type != E.cell_type:
                raise ValueError("element cell type must match its domain cell")

            if E.value_shape != first.value_shape or E.map_type != first.map_type:
                raise ValueError("elements must have a common value shape and map type")

    def __getitem__(self, cell_slot: int) -> BasixSpace:
        """Return the reference-cell space and local DOF layout for a topology slot."""
        if isinstance(self.domain, nodes.Domain):
            raise TypeError("A named domain has no topology slots")

        if type(cell_slot) is not int:
            raise TypeError("cell slot must be an integer")

        if not 0 <= cell_slot < len(self.element_data):
            raise IndexError("cell slot is outside the space")

        return type(self)(
            self.domain.cell_types[cell_slot],
            (self.element_data[cell_slot],),
            self.scalar_type,
        )

    @cached_property
    def elements(self):
        return tuple(data.native for data in self.element_data)

    @property
    def value_shape(self):
        shape = tuple(self.elements[0].value_shape)
        if isinstance(self.domain, nodes.Domain):
            return mapped_shape(self.law, shape, self.domain)

        return shape

    @property
    def law(self):
        # The transformation law of the map type of the element, as Basix names the six maps.
        match self.elements[0].map_type:
            case basix.MapType.identity:
                return transformation_law((), 0)
            case basix.MapType.covariantPiola:
                return transformation_law(("covariant",), 0)
            case basix.MapType.contravariantPiola:
                return transformation_law(("contravariant",), 1)
            case basix.MapType.doubleCovariantPiola:
                return transformation_law(("covariant", "covariant"), 0)
            case basix.MapType.doubleContravariantPiola:
                return transformation_law(("contravariant", "contravariant"), 2)
            case basix.MapType.L2Piola:
                return transformation_law((), 1)

        raise ValueError(f"no transformation law for {self.elements[0].map_type}")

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
    def domain(self) -> nodes.AbstractTopology | nodes.Domain:
        return self._domain

    @property
    def scalar_type(self) -> types.NumericalScalarType:
        return self._scalar_type


def element_and_value(
    space: nodes.AbstractSpace,
) -> tuple[BasixSpace | None, nodes.ValueSpace | None]:
    """Separate a native basis and an optional independent value factor."""
    factors, value = split_value(space)
    if len(factors) != 1 or not isinstance(factors[0], BasixSpace):
        return None, None

    base = factors[0]
    if value is not None and base.value_shape:
        return None, None

    return base, value


@overload
def function_space(
    domain: nodes.AbstractTopology | nodes.Domain,
    *elements: FiniteElement,
    scalar_type: types.NumericalScalarType = "real",
) -> BasixSpace: ...


@overload
def function_space(
    domain: nodes.Mesh | Subentity | Interface,
    *elements: FiniteElement,
    scalar_type: types.NumericalScalarType = "real",
) -> nodes.MappedSpace: ...


def function_space(
    domain: nodes.AbstractTopology | nodes.Domain | nodes.Mesh | Subentity | Interface,
    *elements: FiniteElement,
    scalar_type: types.NumericalScalarType = "real",
) -> BasixSpace | nodes.MappedSpace:
    """Declare a space on a named domain, reference topology, mesh or subentity.

    On a named domain, supply one element. Its map determines the physical
    value shape. On a reference topology, supply one element per cell slot
    in slot order. These spaces retain the native reference value shape.
    """
    domain = as_domain(domain)
    if isinstance(domain, nodes.Mesh):
        reference = function_space(domain.topology, *elements, scalar_type=scalar_type)
        if any(e.interpolation_nderivs for e in reference.elements):
            raise NotImplementedError("physical spaces with derivative DOFs are not implemented")

        return mapped_space(reference, domain, reference.law)

    data = tuple(element_data(element) for element in elements)
    return BasixSpace(domain, data, scalar_type)
