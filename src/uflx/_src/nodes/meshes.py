# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Meshes, their cells and sides, and mapped fields."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, ClassVar, Literal, cast, final

from typing_extensions import Protocol, override, runtime_checkable

from ..typing import NumericalScalarType, Variance
from .base import Base
from .caching import cached
from .domains import (
    AbstractCoordinateDomain,
    AbstractDomain,
    AbstractReferenceCell,
    coordinate_dimension,
    is_coordinate_domain,
    is_coordinate_expression,
)
from .expressions import AbstractExpression
from .indices import Index
from .scalar_types import ScalarType, numerical_type
from .spaces import AbstractFunctionSpace, unconjugated_space
from .topology import AbstractTopology

if TYPE_CHECKING:
    from ..typing.nodes import ArgumentSpaces
    from .domains import FieldDomain
    from .indices import AbstractExtent
    from .maps import DomainMap, PullBack


@final
class Mesh(AbstractDomain):
    identifier = "uflx.Mesh"
    value_fields = index_fields = labels = binding_fields = scope = ()

    coordinate_function: AbstractExpression
    _ambient_domain: AbstractCoordinateDomain

    def __getitem__(self, cell_slot: int) -> CellMap:
        from ..meshes import cell_map

        return cell_map(self, cell_slot)

    def __iter__(self) -> Iterator[CellMap]:
        for slot in range(len(self.topology.cell_types)):
            yield self[slot]

    @property
    def ambient_domain(self) -> AbstractCoordinateDomain:
        return self._ambient_domain

    @property
    def topology(self) -> AbstractTopology:
        domain = self.coordinate_function.domain
        if not isinstance(domain, AbstractTopology):
            raise TypeError("mesh coordinates require a topology")
        return domain

    @property
    def dimension(self) -> int:
        return self.topology.dimension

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
        if not is_coordinate_expression(f, self.ambient_domain):
            raise ValueError("invalid mesh coordinates")
        if topology.dimension > coordinate_dimension(self):
            raise ValueError("mesh dimension exceeds ambient dimension")


@final
class CellMap(Base):
    identifier = "uflx.CellMap"
    value_fields = index_fields = labels = binding_fields = scope = ()
    target: AbstractTopology | Mesh
    cell_slot: int
    free_indices: ClassVar[tuple[()]] = ()

    @property
    def source(self) -> AbstractReferenceCell:
        return cast("AbstractReferenceCell", self.target.topology.cell_types[self.cell_slot])

    @property
    @cached
    def parameterisation(self) -> PullBack:
        from .maps import PullBack

        if not isinstance(self.target, Mesh):
            raise TypeError("a topology cell has no parameterisation")
        return PullBack(self.target.coordinate_function, self.target.topology[self.cell_slot])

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
class SideMap(Base):
    identifier = "uflx.SideMap"
    value_fields = index_fields = labels = binding_fields = scope = ()
    source: Mesh | AbstractTopology
    entries: tuple[tuple[CellMap, DomainMap], ...]

    @property
    def target(self) -> Mesh | AbstractTopology:
        return self.entries[0][0].target

    free_indices: ClassVar[tuple[()]] = ()

    @override
    def _validate(self) -> None:
        from .maps import DomainMap

        if self.entries == ():
            raise ValueError("at least one cell-map entry is required")
        if not isinstance(cast("object", self.source), (Mesh, AbstractTopology)):
            raise ValueError("invalid side source")
        S = self.source.topology
        if len(self.entries) != len(S.cell_types):
            raise ValueError("one side entry is required per source slot")
        for F, entry in zip(S.cell_types, self.entries, strict=True):
            if len(entry) != 2:
                raise ValueError("a side entry is a cell handle and an inclusion")
            cell, A = entry
            if not isinstance(cast("object", cell), CellMap):
                raise TypeError("side-map entries require CellMap handles")
            if cell.target != self.target:
                raise ValueError("side-map entries must have a common parent")
            if not isinstance(F, AbstractReferenceCell):
                raise ValueError("source cell must be a reference cell")
            if not isinstance(cast("object", A), DomainMap):
                raise ValueError("side inclusion must be a DomainMap")
            if A.source != F:
                raise ValueError("side inclusion source differs from source reference cell")
            if A.target != cell.source:
                raise ValueError("side inclusion target differs from parent reference cell")
            if A.free_indices != ():
                raise ValueError("side inclusions must have no free indices")


@final
class TransformationLaw(Base):
    identifier = "uflx.TransformationLaw"
    value_fields = index_fields = labels = binding_fields = scope = ()
    # The transformation law of a tensor density: a variance for each of the last axes, the
    # others unchanged, and a weight.
    variances: tuple[Variance, ...]
    weight: int

    def dual(self) -> TransformationLaw:
        """Return the law for a dual tensor that pairs with this tensor to give a scalar."""
        return TransformationLaw(
            tuple("contravariant" if v == "covariant" else "covariant" for v in self.variances),
            -self.weight,
        )

    def mapped_shape(
        self, shape: tuple[int | AbstractExtent, ...], mesh: Mesh
    ) -> tuple[int | AbstractExtent, ...]:
        """Shape of a reference value after transport onto the mesh."""
        p = len(self.variances)
        if p > 0 and shape[-p:] != (mesh.dimension,) * p:
            raise ValueError("transformed axes have the wrong extent")
        return (*shape[: len(shape) - p], *(coordinate_dimension(mesh),) * p)

    @override
    def _validate(self) -> None:
        if any(v not in ("covariant", "contravariant") for v in self.variances):
            raise ValueError("unknown variance")
        if type(self.weight) is not int:
            raise TypeError("weight must be an integer")


@runtime_checkable
class MappedFunctionSpace(Protocol):
    """A function space whose physical values are push-forwards of reference values."""

    @property
    def domain(self) -> Mesh: ...

    @property
    def reference_space(self) -> AbstractFunctionSpace: ...

    @property
    def law(self) -> TransformationLaw: ...

    @property
    def value_shape(self) -> tuple[int | AbstractExtent, ...]: ...


def mapped_representation(space: object) -> MappedFunctionSpace | None:
    """Conjugation preserves the real mesh transformation and coefficient layout."""
    space = unconjugated_space(space)
    return space if isinstance(space, MappedFunctionSpace) else None


@final
class MappedSpace(AbstractFunctionSpace):
    """The image of a topology space under a mesh's cell transformations."""

    identifier = "uflx.MappedSpace"
    value_fields = index_fields = labels = binding_fields = scope = ()
    reference_space: AbstractFunctionSpace
    mesh: Mesh
    law: TransformationLaw

    @override
    def tensor_product_with(self, right: AbstractFunctionSpace) -> MappedSpace | None:
        reference = self.reference_space.tensor_product_with(right)
        if reference is None:
            return None
        return MappedSpace(reference, self.mesh, self.law)

    @property
    def domain(self) -> Mesh:
        return self.mesh

    @property
    def scalar_type(self) -> NumericalScalarType:
        return self.reference_space.scalar_type

    @property
    def argument_spaces(self) -> ArgumentSpaces:
        return self.reference_space.argument_spaces

    @property
    @cached
    def value_shape(self) -> tuple[int | AbstractExtent, ...]:
        return self.law.mapped_shape(self.reference_space.value_shape, self.mesh)

    @override
    def _validate(self) -> None:
        if self.reference_space.domain != self.mesh.topology or self.argument_spaces != ():
            raise ValueError("a mapped field space requires a space on the mesh topology")
        _ = self.value_shape


@final
class ReferenceValue(AbstractExpression):
    """Reference components of a physical field in a specified mapped representation."""

    identifier = "uflx.ReferenceValue"
    is_terminal = False
    is_pointwise = False
    requires_matching_domains = False
    value_fields = ("expression",)
    commuting = ("expression",)
    index_fields = labels = binding_fields = scope = ()
    expression: AbstractExpression
    space: MappedFunctionSpace

    def expand_pullback(self, mapping: DomainMap | CellMap | SideMap) -> AbstractExpression:
        from ..rules.coordinates import transformed
        from .forms import Function
        from .maps import PullBack

        match self.expression, mapping:
            case Function(mapped_space=self.space), _:
                return PullBack(self, mapping)
            case expression, CellMap(self.domain, slot):
                cell = self.space.domain[slot]
                return transformed(
                    PullBack(expression, cell), self.space.law, cell, inverse_map=True
                )
            case _:
                return PullBack(self, mapping)

    @property
    def domain(self) -> AbstractTopology:
        return self.space.domain.topology

    @property
    def value_shape(self) -> tuple[int | AbstractExtent, ...]:
        return self.space.reference_space.value_shape

    @property
    def free_indices(self) -> tuple[tuple[Index, int | AbstractExtent], ...]:
        return self.expression.free_indices

    @property
    def argument_spaces(self) -> ArgumentSpaces:
        return self.expression.argument_spaces

    @property
    def scalar_type(self) -> NumericalScalarType:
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
    value_fields = commuting = ("expression",)
    index_fields = labels = binding_fields = scope = ()
    # The reference components are transported by one law on each mesh cell.
    expression: AbstractExpression
    mesh: Mesh
    law: TransformationLaw

    def on_reference_cell(self, slot: int) -> AbstractExpression:
        from .calculus import Coordinate
        from .maps import DomainMap, PullBack

        cell = self.mesh.topology[slot]
        K = cell.source
        source = self.expression.domain
        if source is K:
            return self.expression
        if K.factors != () and source == K.factors:
            return PullBack(self.expression, DomainMap(K, Coordinate(K), K.factors))
        return PullBack(self.expression, cell)

    def expand_pullback(self, mapping: DomainMap | CellMap | SideMap) -> AbstractExpression:
        from ..rules.coordinates import transformed
        from .maps import PullBack

        match mapping:
            case CellMap(self.mesh, slot):
                reference = self.on_reference_cell(slot)
                return transformed(reference, self.law, mapping)
            case _:
                return PullBack(self, mapping)

    @property
    @cached
    def value_shape(self) -> tuple[int | AbstractExtent, ...]:
        # A covariant or a contravariant axis has the extent k on the reference cell and n on D.
        return self.law.mapped_shape(self.expression.value_shape, self.mesh)

    @property
    @cached
    def free_indices(self) -> tuple[tuple[Index, int | AbstractExtent], ...]:
        return self.expression.free_indices

    @property
    @cached
    def scalar_type(self) -> NumericalScalarType:
        return numerical_type(self.expression.scalar_type)

    @property
    @cached
    def domain(self) -> FieldDomain | None:
        return self.mesh

    @property
    @cached
    def argument_spaces(self) -> ArgumentSpaces:
        return self.expression.argument_spaces

    @override
    def _validate(self) -> None:
        topology = self.mesh.topology
        if self.expression.domain not in (None, topology):
            for slot in range(len(topology.cell_types)):
                _ = self.on_reference_cell(slot)
        _ = self.value_shape


@final
class Conormal(AbstractExpression):
    identifier = "uflx.Conormal"
    is_terminal = True
    is_pointwise = False
    requires_matching_domains = False
    value_fields = index_fields = labels = binding_fields = scope = commuting = ()
    side_map: SideMap
    reference_conormals: tuple[AbstractExpression, ...]

    def expand_pullback(self, mapping: DomainMap | CellMap | SideMap) -> AbstractExpression | None:
        from ..arithmetic import square_root
        from ..geometry import jacobian
        from ..tensors import inverse, transpose
        from .maps import PullBack

        if not isinstance(mapping, CellMap) or mapping.target != self.domain:
            return None

        slot = mapping.cell_slot
        cell, inclusion = self.side_map.entries[slot]
        inverse_jacobian = PullBack(inverse(jacobian(cell)), inclusion)
        normal = transpose(inverse_jacobian) @ self.reference_conormals[slot]
        return normal / square_root(normal @ normal)

    @property
    @cached
    def value_shape(self) -> tuple[int | AbstractExtent, ...]:

        domain = self.side_map.target
        if not isinstance(domain, Mesh):
            raise TypeError("conormal requires a mesh side")
        return (coordinate_dimension(domain),)

    @property
    @cached
    def scalar_type(self) -> Literal["real"]:
        return ScalarType.real

    @property
    @cached
    def domain(self) -> FieldDomain | None:
        return self.side_map.source

    @property
    @cached
    def free_indices(self) -> tuple[()]:
        return ()

    @property
    @cached
    def argument_spaces(self) -> tuple[()]:
        return ()

    @override
    def _validate(self) -> None:
        if (
            not isinstance(self.side_map.target, Mesh)
            or self.side_map.source.dimension != self.side_map.target.dimension - 1
        ):
            raise ValueError("conormal requires a codimension-one mesh side")

        if len(self.reference_conormals) != len(self.side_map.entries):
            raise ValueError("one reference conormal is required per source slot")
        for (_, A), m in zip(self.side_map.entries, self.reference_conormals, strict=True):
            if m.domain not in (None, A.source):
                raise ValueError("reference conormal has the wrong domain")
            if m.value_shape != (coordinate_dimension(A.target),):
                raise ValueError("reference conormal has the wrong shape")
            if m.scalar_type != ScalarType.real or m.argument_spaces != ():
                raise ValueError("reference conormal must be a real field without arguments")
            if m.free_indices != ():
                raise ValueError("reference conormals must have no free indices")
