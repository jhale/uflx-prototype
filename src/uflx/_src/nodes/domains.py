# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from math import prod
from typing import TYPE_CHECKING, TypeGuard, TypeVar, cast, final

from typing_extensions import override

from .base import Base, label
from .caching import cached
from .expressions import AbstractExpression
from .spaces import AbstractSpace, EuclideanSpace

if TYPE_CHECKING:
    from .. import types
    from .forms import Operator
    from .maps import Inclusion


@final
class Domain(Base):
    """A named integration domain, independent of any parametrisation."""

    identifier = "uflx.Domain"
    label: types.Construction = label()
    dimension: int
    ambient: EuclideanSpace
    parents: tuple[Domain, ...]

    @override
    def _validate(self) -> None:
        if type(self.dimension) is not int:
            raise TypeError("The intrinsic dimension must be an integer")

        if not isinstance(self.ambient, EuclideanSpace):
            raise TypeError("Expected a Euclidean ambient space")

        shape = _fixed_real_shape(self.ambient)
        if shape is None or len(shape) != 1:
            raise ValueError("Expected a fixed-dimensional real vector space")

        if not 0 <= self.dimension <= shape[0]:
            raise ValueError("Invalid intrinsic and geometric dimensions")

        for parent in self.parents:
            if parent.dimension != self.dimension + 1 or parent.ambient != self.ambient:
                raise ValueError("Facet and parent dimensions are incompatible")


@final
class FunctionSpace(AbstractSpace):
    """Fields on a domain, specified by their values or a linear expansion."""

    identifier = "uflx.FunctionSpace"
    label: types.Construction = label()
    _domain: types.SpatialDomain | DisjointUnion
    definition: EuclideanSpace | Operator

    @property
    def argument_spaces(self) -> tuple[()]:
        return ()

    @property
    def domain(self) -> types.SpatialDomain | DisjointUnion:
        return self._domain

    @property
    def value_shape(self) -> tuple[types.Extent, ...]:
        return self.definition.value_shape

    @property
    def scalar_type(self) -> types.NumericalScalarType:
        return self.definition.scalar_type

    @override
    def _validate(self) -> None:
        from .forms import Operator

        if not isinstance(self.domain, DisjointUnion) and not is_spatial_domain(self.domain):
            raise TypeError("Expected a field domain")

        match self.definition:
            case EuclideanSpace():
                return
            case Operator() as E:
                if E.arity != 1 or len(E.argument_spaces) != 1:
                    raise ValueError("Expected a unary expansion")

                if E.free_indices != ():
                    raise ValueError("An expansion cannot have free indices")

                if E.domain is not None and E.domain != self.domain:
                    raise ValueError("Expansion and space must have the same domain")

                from ..linearity import check_multilinear

                check_multilinear(E)
            case _:
                raise TypeError("Expected a Euclidean space or an expansion operator")


class AbstractReferenceCell(Base, ABC):
    """A reference cell with intrinsic coordinates."""

    @property
    def cell_types(self) -> tuple[AbstractReferenceCell]:
        return (self,)

    def __getitem__(self, slot: int) -> Inclusion:
        from ..maps import cell_map

        return cell_map(self, slot)

    def __iter__(self) -> Iterator[Inclusion]:
        yield self[0]

    @property
    @abstractmethod
    def dimension(self) -> int: ...

    @property
    def factors(self) -> tuple[AbstractReferenceCell, ...]:
        """Ordered Cartesian factors in reference-coordinate order."""
        return ()

    @property
    @abstractmethod
    def num_vertices(self) -> int: ...


@final
class DisjointUnion(Base):
    """An ordered disjoint union of reference cells of equal dimension."""

    identifier = "uflx.DisjointUnion"
    cell_types: tuple[AbstractReferenceCell, ...]

    @override
    def _validate(self) -> None:
        if not isinstance(self.cell_types, tuple) or len(self.cell_types) < 2:
            raise ValueError("a disjoint union requires at least two cells")

        if not all(isinstance(K, AbstractReferenceCell) for K in self.cell_types):
            raise TypeError("expected reference cells")

        if any(K.dimension != self.dimension for K in self.cell_types[1:]):
            raise ValueError("reference cells must have the same dimension")

    @property
    def dimension(self) -> int:
        return self.cell_types[0].dimension

    def __getitem__(self, slot: int) -> Inclusion:
        from ..maps import cell_map

        return cell_map(self, slot)

    def __iter__(self) -> Iterator[Inclusion]:
        for slot in range(len(self.cell_types)):
            yield self[slot]


@final
class ParametrisedDomain(Base):
    """A physical domain parametrised by a coordinate field on a reference topology."""

    identifier = "uflx.ParametrisedDomain"

    expression: AbstractExpression
    target: Domain

    @property
    @cached
    def source(self) -> AbstractReferenceCell | DisjointUnion:
        domain = self.expression.domain
        if not isinstance(domain, AbstractReferenceCell | DisjointUnion):
            raise TypeError("coordinate domain must be a reference topology")

        return domain

    def __getitem__(self, slot: int) -> Inclusion:
        from ..maps import cell_map

        return cell_map(self, slot)

    def __iter__(self) -> Iterator[Inclusion]:
        for slot in range(len(self.source.cell_types)):
            yield self[slot]

    @override
    def _validate(self) -> None:
        if not isinstance(self.target, Domain):
            raise TypeError("a parametrised domain requires a named domain")

        validate_coordinates(self.expression, self.target)

        if self.source.dimension != self.target.dimension:
            raise ValueError("reference and target dimensions differ")

        if self.expression.free_indices != ():
            raise ValueError("domain coordinates must have no free indices")


CoordinateDomain = AbstractReferenceCell | EuclideanSpace


def _fixed_real_shape(space: EuclideanSpace) -> tuple[int, ...] | None:
    shape = space.value_shape
    if space.scalar_type == "real" and all(isinstance(n, int) for n in shape):
        return cast(tuple[int, ...], shape)

    return None


def is_coordinate_domain(domain: object) -> TypeGuard[CoordinateDomain]:
    """Accept reference cells and real values of fixed shape, including points."""
    return isinstance(domain, AbstractReferenceCell) or (
        isinstance(domain, EuclideanSpace) and _fixed_real_shape(domain) is not None
    )


def is_spatial_domain(domain: types.FieldDomain | None) -> TypeGuard[types.SpatialDomain]:
    """Check a spatial argument, including every factor of a product."""
    if isinstance(domain, tuple):
        return len(domain) >= 2 and all(is_spatial_domain(d) for d in domain)

    return isinstance(domain, Domain | ParametrisedDomain) or is_coordinate_domain(domain)


def is_point_domain(domain: object) -> TypeGuard[CoordinateDomain]:
    """Identify a zero-dimensional coordinate domain, excluding meshes of vertices."""
    if isinstance(domain, EuclideanSpace):
        shape = _fixed_real_shape(domain)
        return shape is not None and 0 in shape

    return isinstance(domain, AbstractReferenceCell) and domain.dimension == 0


_D = TypeVar("_D", bound=Base)


def replace_factor(
    domain: types.Argument[_D], factor: types.FieldDomain, replacement: types.Argument[_D] | None
) -> types.Argument[_D] | None:
    """Replace a unique factor, or remove it and unwrap singleton groups."""
    matches = 0

    def visit(part: types.Argument[_D]) -> types.Argument[_D] | None:
        nonlocal matches
        if part == factor:
            matches += 1
            return replacement

        if isinstance(part, tuple):
            children = tuple(child for d in part if (child := visit(d)) is not None)
            return children[0] if len(children) == 1 else children

        return part

    result = visit(domain)

    if matches == 0:
        raise ValueError("expression and domain are not a valid pair")

    if matches > 1:
        raise ValueError("domain occurs more than once in the product")

    return result


def reference_topology(
    domain: AbstractReferenceCell | DisjointUnion | ParametrisedDomain,
) -> AbstractReferenceCell | DisjointUnion:
    """Return the reference cells used to index a topology or a parametrised domain."""
    match domain:
        case AbstractReferenceCell() | DisjointUnion():
            return domain
        case ParametrisedDomain():
            return domain.source
        case _:
            raise TypeError("expected a topology or a parametrised domain")


def intrinsic_dimension(domain: types.FieldDomain) -> int:
    """Return intrinsic dimension, adding dimensions for product factors."""
    if isinstance(domain, tuple):
        if len(domain) < 2:
            raise ValueError("a product domain needs at least two factors")

        return sum(intrinsic_dimension(d) for d in domain)

    if isinstance(domain, EuclideanSpace):
        return prod(coordinate_shape(domain))

    if isinstance(domain, Domain):
        return domain.dimension

    if isinstance(domain, AbstractReferenceCell | DisjointUnion | ParametrisedDomain):
        return reference_topology(domain).dimension

    raise TypeError("expected a spatial domain")


def ambient_domain(domain: types.SpatialDomain) -> types.Argument[CoordinateDomain]:
    """Return the coordinate domain of a mesh or each factor of a product."""
    if isinstance(domain, tuple):
        if len(domain) < 2:
            raise ValueError("a product domain needs at least two factors")

        return tuple(ambient_domain(d) for d in domain)

    if isinstance(domain, Domain):
        return domain.ambient

    if isinstance(domain, ParametrisedDomain):
        return ambient_domain(domain.target)

    if is_coordinate_domain(domain):
        return domain

    raise TypeError("expected a spatial domain")


def coordinate_shape(domain: types.FieldDomain) -> tuple[int, ...]:
    """Shape of one point. Products concatenate the flattened factor coordinates."""
    if isinstance(domain, EuclideanSpace):
        shape = _fixed_real_shape(domain)
        if shape is None:
            raise TypeError("coordinate domain requires fixed real values")

        return shape

    if isinstance(domain, tuple):
        if len(domain) < 2:
            raise ValueError("a product domain needs at least two factors")

        return (sum(ambient_dimension(d) for d in domain),)

    if isinstance(domain, Domain):
        return coordinate_shape(domain.ambient)

    if isinstance(domain, ParametrisedDomain):
        return coordinate_shape(domain.target)

    if isinstance(domain, AbstractReferenceCell | DisjointUnion):
        return (domain.dimension,)

    raise TypeError("expected a spatial domain")


def ambient_dimension(domain: types.FieldDomain) -> int:
    """Number of ambient scalar coordinates, including one for a scalar point."""
    return prod(coordinate_shape(domain))


def factor_coordinate_range(domain: types.FieldDomain, factor: types.FieldDomain) -> range:
    """Locate a factor already validated as unique, including a grouped product."""
    pending = [domain]
    start = 0

    while len(pending) > 0:
        part = pending.pop()
        if part == factor:
            return range(start, start + ambient_dimension(part))

        if isinstance(part, tuple):
            pending.extend(reversed(part))
        else:
            start += ambient_dimension(part)

    raise ValueError("expression and domain are not a valid pair")


def is_coordinate_product(domain: types.FieldDomain) -> TypeGuard[types.Argument[CoordinateDomain]]:
    if isinstance(domain, tuple):
        return len(domain) >= 2 and all(is_coordinate_product(d) for d in domain)

    return is_coordinate_domain(domain)


def is_coordinate_target(
    target: types.FieldDomain | None,
) -> TypeGuard[types.Argument[CoordinateDomain] | Domain]:
    """Points can lie in a named domain or a product of coordinate domains."""
    return isinstance(target, Domain) or (target is not None and is_coordinate_product(target))


def validate_coordinates(
    x: AbstractExpression, target: types.Argument[CoordinateDomain] | Domain
) -> None:
    """Check the value at one source point against the target's ambient coordinates."""
    if not isinstance(x, AbstractExpression):
        raise TypeError("expected a coordinate expression")

    if not is_coordinate_target(target):
        raise TypeError("expected a coordinate domain as target")

    if (
        x.scalar_type != "real"
        or x.argument_spaces != ()
        or x.value_shape != coordinate_shape(target)
    ):
        raise ValueError("invalid coordinate expression")
