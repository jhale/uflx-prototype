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
    ConjugateSpace,
    EuclideanSpace,
    MappedSpace,
    Mesh,
    ScalarType,
    SymmetricSpace,
    TransformationLaw,
)
from uflx.typing import MappedFunctionSpace, NumericalScalarType

from ._elements import BuiltinElement, CustomElement, element_data
from .cells import BasixCell


def _dof_offsets(spaces):
    """Return each member's starting DOF offset followed by the total width."""
    return tuple(accumulate((space.num_dofs for space in spaces), initial=0))


def as_basix_space(space: AbstractFunctionSpace) -> BasixSpace | None:
    """Return the Basix reference space underlying a field's space, if any."""
    if isinstance(space, ConjugateSpace):
        space = space.space
    if isinstance(space, MappedFunctionSpace):
        return as_basix_space(space.reference_space)
    return space if isinstance(space, BasixSpace) else None


class BasixSpace(AbstractFunctionSpace):
    """A Basix finite element on a reference cell or a topology."""

    identifier = "uflx_basix.BasixSpace"
    value_fields = index_fields = labels = binding_fields = scope = ()

    _domain: AbstractTopology | BasixCell
    element_data: tuple[BuiltinElement | CustomElement, ...]
    _scalar_type: NumericalScalarType
    block_shape: tuple[int, ...]

    argument_spaces = ()
    symmetry = False

    def _validate(self):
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
        if not isinstance(self.domain, AbstractTopology):
            raise TypeError("cell indexing requires a space on a topology")
        if type(cell_slot) is not int:
            raise TypeError("cell slot must be an integer")
        if not 0 <= cell_slot < len(self.element_data):
            raise IndexError("cell slot is outside the space")

        return type(self)(
            self.domain.cell_types[cell_slot],
            (self.element_data[cell_slot],),
            self.scalar_type,
            self.block_shape,
        )

    def element(self, j):
        return self.elements[j]

    @cached_property
    def elements(self):
        return tuple(data.native for data in self.element_data)

    @property
    def block_size(self):
        return prod(self.block_shape)

    @cached_property
    def block_components(self) -> tuple[int, ...]:
        """Packed DOF component for each row-major block entry."""
        return tuple(range(self.block_size))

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
    def cell_dofs(self) -> tuple[range, ...]:
        # Packed cell-local coefficients. Vertex labels never identify field DOFs.
        rows, offset = [], 0
        for E in self.elements:
            size = E.dim * self.block_size
            rows.append(range(offset, offset + size))
            offset += size

        return tuple(rows)

    @property
    def num_dofs(self):
        return self.cell_dofs[-1].stop

    @property
    def domain(self) -> AbstractTopology | BasixCell:
        return self._domain

    @property
    def scalar_type(self) -> NumericalScalarType:
        return self._scalar_type


class _SymmetricBasixSpace(BasixSpace):
    identifier = "uflx_basix.SymmetricBasixSpace"
    value_fields = index_fields = labels = binding_fields = scope = ()
    symmetry = True

    def _validate(self):
        super()._validate()
        if len(self.block_shape) != 2 or self.block_shape[0] != self.block_shape[1]:
            raise ValueError("symmetric blocks require a square rank-two shape")

    @property
    def block_size(self):
        n = self.block_shape[0]
        return n * (n + 1) // 2

    @cached_property
    def block_components(self) -> tuple[int, ...]:
        n = self.block_shape[0]

        def slot(i: int, j: int) -> int:
            row, col = max(i, j), min(i, j)
            return row * (row + 1) // 2 + col

        return tuple(slot(i, j) for i in range(n) for j in range(n))


@overload
def function_space(
    domain: AbstractTopology,
    *elements: FiniteElement,
    scalar_type: NumericalScalarType = ScalarType.real,
) -> BasixSpace: ...


@overload
def function_space(
    domain: Mesh,
    *elements: FiniteElement,
    scalar_type: NumericalScalarType = ScalarType.real,
) -> MappedSpace: ...


def function_space(
    domain: AbstractTopology | Mesh,
    *elements: FiniteElement,
    scalar_type: NumericalScalarType = ScalarType.real,
) -> BasixSpace | MappedSpace:
    """Declare a space on a topology or a physical mesh.

    Supply exactly one element per topology slot, in slot order.
    Each element supplies its native value shape.
    """
    topology = domain.topology if isinstance(domain, Mesh) else domain

    data = tuple(element_data(element) for element in elements)
    reference = BasixSpace(topology, data, scalar_type, ())

    if isinstance(domain, Mesh):
        if any(e.interpolation_nderivs for e in reference.elements):
            raise NotImplementedError("physical spaces with derivative DOFs are not implemented")
        return MappedSpace(reference, domain, reference.law)
    return reference


@overload
def tensor_product(space: BasixSpace, factor: EuclideanSpace | SymmetricSpace) -> BasixSpace: ...


@overload
def tensor_product(space: MappedSpace, factor: EuclideanSpace | SymmetricSpace) -> MappedSpace: ...


def tensor_product(
    space: BasixSpace | MappedSpace, factor: EuclideanSpace | SymmetricSpace
) -> BasixSpace | MappedSpace:
    """Make one copy of a scalar Basix space per independent component of the factor.

    Coefficients are interleaved at each scalar DOF in row-major component order.
    For a symmetric matrix factor, each scalar DOF stores its lower triangle
    in row order, with no off-diagonal scaling.
    """
    reference = space.reference_space if isinstance(space, MappedSpace) else space
    if not isinstance(reference, BasixSpace) or not isinstance(
        factor, EuclideanSpace | SymmetricSpace
    ):
        raise TypeError("expected a Basix field space and a Euclidean or symmetric matrix factor")
    if factor.value_shape == ():
        return space
    if reference.value_shape != ():
        raise ValueError("blocked spaces require a scalar base space")
    space_type = _SymmetricBasixSpace if isinstance(factor, SymmetricSpace) else BasixSpace
    blocked = space_type(
        reference.domain, reference.element_data, reference.scalar_type, factor.value_shape
    )
    if isinstance(space, MappedSpace):
        return MappedSpace(blocked, space.mesh, space.law)
    return blocked
