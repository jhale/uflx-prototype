# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Meshes, their cells and sides, and mapped fields."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, ClassVar, Literal, final

from typing_extensions import override

from . import protocols, scalar_types
from .base import Base, value
from .caching import cached
from .domains import (
    AbstractReferenceCell,
    AbstractTopology,
    CoordinateDomain,
    ambient_dimension,
    intrinsic_dimension,
    is_coordinate_domain,
    is_coordinate_expression,
)
from .expressions import AbstractExpression
from .scalar_types import numerical_type
from .spaces import AbstractSpace, unconjugated_space

if TYPE_CHECKING:
    from .. import types
    from .indices import AbstractExtent


@final
class Mesh(Base):
    identifier = "uflx.Mesh"

    coordinate_function: AbstractExpression
    ambient_domain: CoordinateDomain

    def __getitem__(self, cell_slot: int) -> CellMap:
        from ..maps import cell_map

        return cell_map(self, cell_slot)

    def __iter__(self) -> Iterator[CellMap]:
        for slot in range(len(self.topology.cell_types)):
            yield self[slot]

    @property
    def topology(self) -> AbstractTopology:
        domain = self.coordinate_function.domain
        if not isinstance(domain, AbstractTopology):
            raise TypeError("mesh coordinates require a topology")

        return domain

    @override
    def _validate(self) -> None:
        if not is_coordinate_domain(self.ambient_domain):
            raise TypeError("expected a coordinate domain for the mesh")

        f = self.coordinate_function
        topology = self.topology

        if any(not isinstance(K, AbstractReferenceCell) for K in topology.cell_types):
            raise ValueError("mesh cells must be reference cells")

        if f.free_indices != ():
            raise ValueError("mesh coordinates must have no free indices")

        if len(f.value_shape) != 1 or not is_coordinate_expression(f, self.ambient_domain):
            raise ValueError("invalid mesh coordinates")

        if topology.dimension > ambient_dimension(self):
            raise ValueError("mesh dimension exceeds ambient dimension")


@final
class CellMap(Base):
    identifier = "uflx.CellMap"

    target: AbstractTopology | Mesh
    cell_slot: int
    free_indices: ClassVar[tuple[()]] = ()

    @property
    def source(self) -> AbstractReferenceCell:
        return self.target.topology.cell_types[self.cell_slot]

    @property
    @cached
    def parameterisation(self) -> AbstractExpression:
        from ..maps import pull_back

        if not isinstance(self.target, Mesh):
            raise TypeError("a topology cell has no parameterisation")

        if isinstance(self.target.topology, AbstractReferenceCell):
            return self.target.coordinate_function

        return pull_back(self.target.coordinate_function, self.target.topology[self.cell_slot])

    @override
    def _validate(self) -> None:
        if type(self.cell_slot) is not int:
            raise TypeError("cell slot must be an integer")

        cells = self.target.topology.cell_types
        if not 0 <= self.cell_slot < len(cells):
            raise ValueError("invalid cell slot")

        if not isinstance(cells[self.cell_slot], AbstractReferenceCell):
            raise ValueError("cell must be a reference cell")


@final
class TransformationLaw(Base):
    identifier = "uflx.TransformationLaw"

    # The transformation law of a tensor density: a variance for each of the last axes, the
    # others unchanged, and a weight.
    variances: tuple[Literal["covariant", "contravariant"], ...]
    weight: int

    def dual(self) -> TransformationLaw:
        """Return the law for a dual tensor that pairs with this tensor to give a scalar."""
        from ..meshes import transformation_law

        return transformation_law(
            tuple("contravariant" if v == "covariant" else "covariant" for v in self.variances),
            -self.weight,
        )

    def mapped_shape(
        self, shape: tuple[int | AbstractExtent, ...], mesh: Mesh
    ) -> tuple[int | AbstractExtent, ...]:
        """Shape of a reference value after transport onto the mesh."""
        p = len(self.variances)
        if p > 0 and shape[-p:] != (intrinsic_dimension(mesh),) * p:
            raise ValueError("transformed axes have the wrong extent")

        return (*shape[: len(shape) - p], *(ambient_dimension(mesh),) * p)

    @override
    def _validate(self) -> None:
        if any(v not in ("covariant", "contravariant") for v in self.variances):
            raise ValueError("unknown variance")

        if type(self.weight) is not int:
            raise TypeError("weight must be an integer")


def mapped_representation(space: object) -> protocols.MappedFunctionSpace | None:
    """Conjugation preserves the real mesh transformation and coefficient layout."""

    space = unconjugated_space(space)
    return space if isinstance(space, protocols.MappedFunctionSpace) else None


@final
class MappedSpace(AbstractSpace):
    """Map a topology space or the same product basis on each mesh cell."""

    identifier = "uflx.MappedSpace"

    reference_space: AbstractSpace
    mesh: Mesh
    law: TransformationLaw

    @property
    def domain(self) -> Mesh:
        return self.mesh

    @property
    def scalar_type(self) -> scalar_types.NumericalScalarType:
        return self.reference_space.scalar_type

    @property
    def argument_spaces(self) -> tuple[types.Argument[AbstractSpace], ...]:
        return self.reference_space.argument_spaces

    @property
    @cached
    def value_shape(self) -> tuple[int | AbstractExtent, ...]:
        return self.law.mapped_shape(self.reference_space.value_shape, self.mesh)

    @override
    def _validate(self) -> None:
        domain = self.reference_space.domain
        if isinstance(domain, tuple):
            if any(cell.source.factors != domain for cell in self.mesh):
                raise ValueError("reference factors must match every mesh cell in order")
        elif domain != self.mesh.topology:
            raise ValueError("a mapped field space requires a space on the mesh topology")

        if self.argument_spaces != ():
            raise ValueError("a mapped field space cannot have argument spaces")

        _ = self.value_shape


@final
class ReferenceValue(AbstractExpression):
    """Reference components of a physical field in a specified mapped representation."""

    identifier = "uflx.ReferenceValue"
    is_terminal = False
    is_pointwise = False
    requires_matching_domains = False
    expression: AbstractExpression = value()
    space: protocols.MappedFunctionSpace
    linear_in = ((expression,),)

    def expand_pullback(self, mapping: types.Map) -> AbstractExpression:
        from ..maps import pull_back
        from ..rules.coordinates import transformed
        from .forms import Function

        match self.expression, mapping:
            case Function(mapped_space=self.space), _:
                return pull_back(self, mapping)

            # On an embedded cell KJ is the identity, while JK is a projector.
            case PushForward(mesh=self.space.domain, law=self.space.law) as field, CellMap(
                self.domain, slot
            ):
                return field.on_reference_cell(slot)

            case expression, CellMap(self.domain, slot):
                cell = self.space.domain[slot]
                return transformed(
                    pull_back(expression, cell), self.space.law, cell, inverse_map=True
                )

            case _:
                return pull_back(self, mapping)

    @property
    def domain(self) -> AbstractTopology:
        return self.space.domain.topology

    @property
    def value_shape(self) -> tuple[int | AbstractExtent, ...]:
        return self.space.reference_space.value_shape

    @property
    def scalar_type(self) -> scalar_types.NumericalScalarType:
        return numerical_type(self.expression.scalar_type)

    @override
    def _validate(self) -> None:
        if self.expression.domain not in (None, self.space.domain):
            raise ValueError("reference value requires a field on the mapped mesh")

        if self.expression.value_shape != self.space.value_shape:
            raise ValueError("physical value shape differs from the mapped space")


@final
class PushForward(AbstractExpression):
    identifier = "uflx.PushForward"
    is_terminal = False
    is_pointwise = False
    requires_matching_domains = False
    # The reference components are transported by one law on each mesh cell.
    expression: AbstractExpression = value()
    mesh: Mesh
    law: TransformationLaw
    linear_in = ((expression,),)

    def on_reference_cell(self, slot: int) -> AbstractExpression:
        from ..calculus import coordinate
        from ..maps import domain_map, pull_back

        cell = self.mesh.topology[slot]
        K = cell.source
        source = self.expression.domain

        if source is K and not isinstance(self.expression, ReferenceValue):
            return self.expression

        if K.factors != () and source == K.factors:
            return pull_back(self.expression, domain_map(K, coordinate(K), K.factors))

        return pull_back(self.expression, cell)

    def expand_pullback(
        self, mapping: types.Map
    ) -> AbstractExpression | tuple[AbstractExpression, TransformationLaw]:
        from ..maps import pull_back

        match mapping:
            case CellMap(self.mesh, slot):
                return self.on_reference_cell(slot), self.law
            case _:
                return pull_back(self, mapping)

    @property
    @cached
    def value_shape(self) -> tuple[int | AbstractExtent, ...]:
        # A covariant or a contravariant axis has the extent k on the reference cell and n on D.
        return self.law.mapped_shape(self.expression.value_shape, self.mesh)

    @property
    @cached
    def scalar_type(self) -> scalar_types.NumericalScalarType:
        return numerical_type(self.expression.scalar_type)

    @property
    @cached
    def domain(self) -> types.FieldDomain | None:
        return self.mesh

    @override
    def _validate(self) -> None:
        topology = self.mesh.topology
        if self.expression.domain not in (None, topology):
            for slot in range(len(topology.cell_types)):
                _ = self.on_reference_cell(slot)

        _ = self.value_shape
