# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from abc import ABC, abstractmethod
from math import prod
from typing import TYPE_CHECKING, TypeGuard, TypeVar, cast, final

from typing_extensions import override

from .base import Base, label
from .expressions import AbstractExpression
from .spaces import AbstractSpace, EuclideanSpace, Image

if TYPE_CHECKING:
    from .. import types


@final
class Domain(Base):
    """A named region with an intrinsic dimension and an ambient space."""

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
    """Fields on a fixed domain with values in a domain-independent space."""

    identifier = "uflx.FunctionSpace"
    label: types.Construction = label()
    _domain: types.SpatialDomain
    values: EuclideanSpace | Image

    @property
    def argument_spaces(self) -> tuple[()]:
        return ()

    @property
    def domain(self) -> types.SpatialDomain:
        return self._domain

    @property
    def value_shape(self) -> tuple[types.Extent, ...]:
        return self.values.value_shape

    @property
    def scalar_type(self) -> types.NumericalScalarType:
        return self.values.scalar_type

    @override
    def _validate(self) -> None:
        if not is_spatial_domain(self.domain):
            raise TypeError("Expected a field domain")

        if not isinstance(self.values, EuclideanSpace | Image) or self.values.domain is not None:
            raise TypeError("Expected a Euclidean space or a domain-independent image")


class AbstractReferenceCell(Base, ABC):
    """A reference cell with intrinsic coordinates."""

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


def is_spatial_domain(domain: types.SpatialDomain | None) -> TypeGuard[types.SpatialDomain]:
    """Check a spatial argument, including every factor of a product."""
    if isinstance(domain, tuple):
        return len(domain) >= 2 and all(is_spatial_domain(d) for d in domain)

    return isinstance(domain, Domain) or is_coordinate_domain(domain)


def is_point_domain(domain: object) -> TypeGuard[CoordinateDomain]:
    """Identify a zero-dimensional coordinate domain, excluding meshes of vertices."""
    if isinstance(domain, EuclideanSpace):
        shape = _fixed_real_shape(domain)
        return shape is not None and 0 in shape

    return isinstance(domain, AbstractReferenceCell) and domain.dimension == 0


_D = TypeVar("_D", bound=Base)


def replace_factor(
    domain: types.Argument[_D], factor: types.SpatialDomain, replacement: types.Argument[_D] | None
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


def intrinsic_dimension(domain: types.SpatialDomain) -> int:
    """Return intrinsic dimension, adding dimensions for product factors."""
    if isinstance(domain, tuple):
        if len(domain) < 2:
            raise ValueError("a product domain needs at least two factors")

        return sum(intrinsic_dimension(d) for d in domain)

    if isinstance(domain, EuclideanSpace):
        return prod(coordinate_shape(domain))

    if isinstance(domain, Domain):
        return domain.dimension

    if isinstance(domain, AbstractReferenceCell):
        return domain.dimension

    raise TypeError("expected a spatial domain")


def ambient_domain(domain: types.SpatialDomain) -> types.Argument[CoordinateDomain]:
    """Return the coordinate domain of a mesh or each factor of a product."""
    if isinstance(domain, tuple):
        if len(domain) < 2:
            raise ValueError("a product domain needs at least two factors")

        return tuple(ambient_domain(d) for d in domain)

    if isinstance(domain, Domain):
        return domain.ambient

    if is_coordinate_domain(domain):
        return domain

    raise TypeError("expected a spatial domain")


def coordinate_shape(domain: types.SpatialDomain) -> tuple[int, ...]:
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

    if isinstance(domain, AbstractReferenceCell):
        return (domain.dimension,)

    raise TypeError("expected a spatial domain")


def ambient_dimension(domain: types.SpatialDomain) -> int:
    """Number of ambient scalar coordinates, including one for a scalar point."""
    return prod(coordinate_shape(domain))


def factor_coordinate_range(domain: types.SpatialDomain, factor: types.SpatialDomain) -> range:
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


def validate_coordinates(x: AbstractExpression, target: types.SpatialDomain) -> None:
    """Check the value at one source point against the target's ambient coordinates."""
    if not isinstance(x, AbstractExpression):
        raise TypeError("expected a coordinate expression")

    if not is_spatial_domain(target):
        raise TypeError("expected a coordinate domain as target")

    if (
        x.scalar_type != "real"
        or x.argument_spaces != ()
        or x.value_shape != coordinate_shape(target)
    ):
        raise ValueError("invalid coordinate expression")
