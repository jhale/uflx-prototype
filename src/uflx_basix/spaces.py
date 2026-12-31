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
import numpy as np
from basix.finite_element import FiniteElement

from uflx import domains, extension, forms, geometry, nodes, types
from uflx.forms import function, mapped_space, tensor_product
from uflx.geometry import (
    composition,
    contravariant_piola,
    covariant_piola,
    transformation_law,
)
from uflx.utilities import space_label

from ._elements import BuiltinElement, CustomElement, element_data
from ._layout import reference_space, split_value
from .cells import BasixCell, cell


def as_basix_space(space: nodes.AbstractSpace) -> BasixSpace | None:
    """Return the Basix reference space underlying a field's space, if any."""
    space = reference_space(space)
    return space if isinstance(space, BasixSpace) else None


class BasixSpace(extension.AbstractSpace):
    """A Basix finite element on a reference topology."""

    identifier = "uflx_basix.BasixSpace"

    _domain: nodes.AbstractReferenceCell | nodes.DisjointUnion
    element_data: tuple[BuiltinElement | CustomElement, ...]
    _scalar_type: types.NumericalScalarType

    argument_spaces = ()

    def _validate(self):
        if self.scalar_type not in ("real", "complex"):
            raise ValueError("numerical operand required")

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
    def elements(self) -> tuple[FiniteElement[np.float32] | FiniteElement[np.float64], ...]:
        return tuple(data.native for data in self.element_data)

    @property
    def value_shape(self):
        return tuple(self.elements[0].value_shape)

    @property
    def law(self):
        # The transformation law of the map type of the element, as Basix names the six maps.
        match self.elements[0].map_type:
            case basix.MapType.identity:
                return composition
            case basix.MapType.covariantPiola:
                return covariant_piola
            case basix.MapType.contravariantPiola:
                return contravariant_piola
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
    def domain(self) -> nodes.AbstractReferenceCell | nodes.DisjointUnion:
        return self._domain

    @property
    def scalar_type(self) -> types.NumericalScalarType:
        return self._scalar_type


@space_label.register
def _basix_label(space: BasixSpace) -> str:
    elements = ", ".join(f"{e.cell_type.name} {e.family.name}{e.degree}" for e in space.elements)
    return f"BasixSpace({elements})"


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


def _check_hermite_triangle(reference: BasixSpace, domain: nodes.ParametrisedDomain) -> None:
    if (
        len(reference.elements) != 1
        or reference.elements[0].family != basix.ElementFamily.Hermite
        or reference.elements[0].cell_type != basix.CellType.triangle
        or domain.target.geometric_dimension != 2
    ):
        raise NotImplementedError("physical derivative DOFs require a planar Hermite triangle")


def cell_space(space: nodes.AbstractSpace, slot: int) -> nodes.AbstractSpace:
    """Restrict a finite element space to one cell, preserving its component law."""
    if isinstance(space, nodes.MappedSpace) and isinstance(space.domain, nodes.ParametrisedDomain):
        cell = space.domain[slot]
        domain = domains.parametrised_domain(geometry.cell_coordinates(cell))
        return mapped_space(cell_space(space.reference_space, slot), domain, space.law)

    base, values = element_and_value(space)
    if base is None:
        raise ValueError("Expected one Basix element per cell")

    return base[slot] if values is None else tensor_product(base[slot], values)


def basis(space: nodes.AbstractSpace, *, factorise: bool = False) -> nodes.Form:
    """Return the linear form taking real local coefficients to a field.

    The first coefficient axis follows Basix DOF ordering. A trailing value
    factor supplies the remaining axes. For example, a scalar P2 triangle
    with a two-component value factor takes an array of shape (6, 2).

    Spatial products take one axis per factor. With factorise=True this
    also applies to native elements with a Basix tensor product ordering.
    For a disjoint union, select a cell before constructing the basis.

    On a parametrised cell the result includes the space's push-forward.
    Cubic Hermite triangles take physical Cartesian derivatives at each
    vertex. Apply the form before lowering to retain their geometry dependence.

    >>> import basix
    >>> from uflx import forms
    >>> from uflx_basix import cells, spaces
    >>> K = cells.cell(basix.CellType.triangle)
    >>> P2 = basix.create_element(basix.ElementFamily.P, K.cell_type, 2)
    >>> V = spaces.function_space(K, P2)
    >>> B = spaces.basis(V)
    >>> d = forms.function(B.argument_spaces[0], "d")
    >>> u = forms.partial(B, d)
    >>> d.value_shape, u.value_shape
    ((6,), ())
    """
    from .basis import _cell_expansion

    domain = space.domain
    if isinstance(domain, nodes.Domain):
        raise ValueError("Choose a parametrised domain before expanding a mapped basis")

    reference = domain.source if isinstance(domain, nodes.ParametrisedDomain) else domain
    if isinstance(reference, nodes.DisjointUnion):
        raise ValueError("Select a cell before constructing its basis")

    field, argument = _cell_expansion(space, factorise)

    if isinstance(space, nodes.MappedSpace) and isinstance(domain, nodes.ParametrisedDomain):
        field = geometry.push_forward(field, domain, space.law)

    return forms.form(field, argument)


def _cell_field(field: nodes.Function, slot: int) -> nodes.Function:
    space = cell_space(reference_space(field.space), slot)
    return function(space, ("cell", field, slot))


def cell_fields(field: nodes.Function) -> tuple[nodes.Function, ...]:
    """Return the separate coefficient fields of a local topology in cell order."""
    domain = field.domain
    topology = domain.source if isinstance(domain, nodes.ParametrisedDomain) else domain
    if not isinstance(topology, nodes.DisjointUnion):
        return (field,)

    return tuple(_cell_field(field, i) for i in range(len(topology.cell_types)))


@overload
def function_space(
    domain: nodes.AbstractReferenceCell | nodes.DisjointUnion,
    *elements: FiniteElement,
    scalar_type: types.NumericalScalarType = "real",
) -> BasixSpace: ...


@overload
def function_space(
    domain: nodes.Domain | nodes.ParametrisedDomain,
    *elements: FiniteElement,
    scalar_type: types.NumericalScalarType = "real",
) -> nodes.MappedSpace: ...


def function_space(
    domain: nodes.AbstractReferenceCell
    | nodes.DisjointUnion
    | nodes.Domain
    | nodes.ParametrisedDomain,
    *elements: FiniteElement,
    scalar_type: types.NumericalScalarType = "real",
) -> BasixSpace | nodes.MappedSpace:
    """Declare a space on a named domain, reference topology or mesh.

    On a named domain, supply one element. Its map determines the physical
    value shape. On a reference topology, supply one element per cell slot
    in slot order. These spaces retain the native reference value shape.
    """
    if isinstance(domain, nodes.AbstractReferenceCell | nodes.DisjointUnion):
        data = tuple(element_data(element) for element in elements)
        return BasixSpace(domain, data, scalar_type)

    if isinstance(domain, nodes.Domain):
        if len(elements) != 1:
            raise ValueError("Supply one element for a named domain")

        topology = cell(elements[0].cell_type)
    else:
        topology = domain.source

    reference = function_space(topology, *elements, scalar_type=scalar_type)
    if isinstance(domain, nodes.ParametrisedDomain) and any(
        e.interpolation_nderivs > 0 for e in reference.elements
    ):
        _check_hermite_triangle(reference, domain)

    return mapped_space(reference, domain, reference.law)
