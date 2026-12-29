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
    Domain,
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


def mapped_shape(
    law: types.TransformationLaw,
    shape: tuple[int | AbstractExtent, ...],
    mesh: Mesh | Domain | AbstractReferenceCell,
    *,
    inverse_map: bool = False,
) -> tuple[int | AbstractExtent, ...]:
    """Change the trailing axis extents between reference and physical coordinates."""
    from ..meshes import transformation_law

    variances, _ = transformation_law(*law)
    rank = len(variances)

    source, target = intrinsic_dimension(mesh), ambient_dimension(mesh)
    if inverse_map:
        source, target = target, source

    if rank > 0 and shape[-rank:] != (source,) * rank:
        raise ValueError("transformed axes have the wrong extent")

    return (*shape[: len(shape) - rank], *(target,) * rank)


def mapped_representation(space: object) -> protocols.MappedFunctionSpace | None:
    """Conjugation preserves the real mesh transformation and coefficient layout."""

    space = unconjugated_space(space)
    if isinstance(space, protocols.MappedFunctionSpace) and isinstance(space.domain, Mesh):
        return space

    return None


@final
class MappedSpace(AbstractSpace):
    """Transport a space to a target domain using one law for the whole field."""

    identifier = "uflx.MappedSpace"

    reference_space: AbstractSpace
    target: Mesh | Domain | AbstractReferenceCell
    law: types.TransformationLaw

    @property
    def domain(self) -> Mesh | Domain | AbstractReferenceCell:
        return self.target

    @property
    def scalar_type(self) -> scalar_types.NumericalScalarType:
        return self.reference_space.scalar_type

    @property
    def argument_spaces(self) -> tuple[types.Argument[AbstractSpace], ...]:
        return self.reference_space.argument_spaces

    @property
    @cached
    def value_shape(self) -> tuple[int | AbstractExtent, ...]:
        return mapped_shape(self.law, self.reference_space.value_shape, self.target)

    @override
    def _validate(self) -> None:
        domain = self.reference_space.domain
        if isinstance(self.target, Domain):
            factors = domain if isinstance(domain, tuple) else (domain,)
            if not all(
                isinstance(d, AbstractReferenceCell)
                or (isinstance(d, Domain) and d.dimension == d.geometric_dimension)
                for d in factors
            ):
                raise ValueError("Expected full-dimensional source domains or reference cells")

            if domain is None or intrinsic_dimension(domain) != self.target.dimension:
                raise ValueError("Source and target dimensions must agree")

        elif isinstance(self.target, AbstractReferenceCell):
            if not isinstance(domain, tuple) or domain != self.target.factors:
                raise ValueError("Expected the ordered factors of the reference cell")

            if self.law != ((), 0):
                raise ValueError("Identifying product coordinates preserves components")

        elif isinstance(domain, tuple):
            if any(cell.source.factors != domain for cell in self.target):
                raise ValueError("reference factors must match every mesh cell in order")
        elif domain != self.target.topology:
            raise ValueError("a mapped field space requires a space on the mesh topology")

        if self.argument_spaces != ():
            raise ValueError("a mapped field space cannot have argument spaces")

        _ = self.value_shape


@final
class Transport(AbstractExpression):
    """Transport tensor components between a topology and its physical mesh."""

    identifier = "uflx.Transport"
    is_pointwise = False
    expression: AbstractExpression = value()
    mesh: Mesh
    law: types.TransformationLaw
    direction: Literal["physical", "reference"]
    linear_in = ((expression,),)

    @property
    def domain(self) -> Mesh | AbstractTopology:
        return self.mesh if self.direction == "physical" else self.mesh.topology

    @property
    @cached
    def value_shape(self) -> tuple[int | AbstractExtent, ...]:
        return mapped_shape(
            self.law,
            self.expression.value_shape,
            self.mesh,
            inverse_map=self.direction == "reference",
        )

    @property
    @cached
    def scalar_type(self) -> scalar_types.NumericalScalarType:
        return numerical_type(self.expression.scalar_type)

    @property
    def coefficient_space(self) -> protocols.MappedFunctionSpace | None:
        """A matching inverse reads a mapped function's stored coefficients."""
        from .forms import Function

        if self.direction == "reference" and isinstance(self.expression, Function):
            space = self.expression.mapped_space
            if space is not None and space.domain == self.mesh and space.law == self.law:
                return space

        return None

    @override
    def _validate(self) -> None:
        match self.direction:
            case "physical":
                if self.expression.domain not in (None, self.mesh.topology):
                    for slot in range(len(self.mesh.topology.cell_types)):
                        _ = self.on_reference_cell(slot)
            case "reference":
                if self.expression.domain not in (None, self.mesh):
                    raise ValueError("reference value requires a field on the mapped mesh")
            case _:
                raise ValueError("expected physical or reference transport")

        _ = self.value_shape

    def on_reference_cell(self, slot: int) -> AbstractExpression:
        from ..calculus import coordinate
        from ..maps import domain_map, pull_back

        cell = self.mesh.topology[slot]
        K = cell.source
        source = self.expression.domain

        if source is K and not isinstance(self.expression, Transport):
            return self.expression

        if K.factors != () and source == K.factors:
            return pull_back(self.expression, domain_map(K, coordinate(K), K.factors))

        return pull_back(self.expression, cell)

    def expand_pullback(
        self, mapping: types.Map
    ) -> AbstractExpression | tuple[AbstractExpression, types.TransformationLaw]:
        from ..maps import pull_back
        from ..rules.coordinates import transformed

        if not isinstance(mapping, CellMap) or mapping.target != self.domain:
            return pull_back(self, mapping)

        slot = mapping.cell_slot
        if self.direction == "physical":
            return self.on_reference_cell(slot), self.law

        if self.coefficient_space is not None:
            return pull_back(self, mapping)

        # On an embedded cell KJ is the identity, while JK is a projector.
        match self.expression:
            case Transport(_, self.mesh, self.law, "physical") as field:
                return field.on_reference_cell(slot)
            case field:
                cell = self.mesh[slot]
                return transformed(pull_back(field, cell), self.law, cell, inverse_map=True)
