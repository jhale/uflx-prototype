# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from typing import TypeGuard, overload

from . import nodes, types
from .nodes.arguments import argument_leaves, map_argument
from .nodes.caching import cached


def domain(label: types.Construction, dimension: int, geometric_dimension: int) -> nodes.Domain:
    """Declare a domain by name, intrinsic dimension and ambient dimension."""
    return nodes.Domain(label, dimension, geometric_dimension, ())


def facet(label: types.Construction, parent: nodes.Domain, *others: nodes.Domain) -> nodes.Domain:
    """Declare a codimension-one domain with one parent entry per incident side.

    Use facet("B", D) on a boundary and facet("F", D, D) between cells of D.
    Repeated parents represent distinct sides in the declared order.
    """
    return nodes.Domain(label, parent.dimension - 1, parent.geometric_dimension, (parent, *others))


def function_space(
    label: types.Construction,
    domain: types.SpatialDomain,
    shape: tuple[types.Extent, ...],
    *,
    scalar_type: types.NumericalScalarType = "real",
) -> nodes.FunctionSpace:
    """Declare a space of fields on a spatial domain without prescribing a basis."""
    return nodes.FunctionSpace(label, domain, value_space(shape, scalar_type=scalar_type))


def value_space(
    shape: tuple[types.Extent, ...] = (),
    *,
    scalar_type: types.NumericalScalarType = "real",
) -> nodes.ValueSpace:
    """Declare domain-independent values with fixed or runtime axes."""
    return nodes.ValueSpace(shape, scalar_type)


def _fixed(shape: tuple[types.Extent, ...]) -> TypeGuard[tuple[int, ...]]:
    return all(isinstance(n, int) for n in shape)


@cached
def fixed_shape(space: nodes.ValueSpace) -> tuple[int, ...]:
    """Require concrete sizes only for operations that enumerate entries."""
    shape = space.value_shape
    if not _fixed(shape):
        raise ValueError("enumerating components requires fixed extents")

    return shape


def mapped_space(
    reference_space: nodes.AbstractSpace,
    target: nodes.ParametrisedDomain | nodes.Domain | nodes.AbstractReferenceCell,
    law: types.TransformationLaw,
) -> nodes.MappedSpace:
    """Transport a space to a target with a prescribed component transformation.

    For a named target the coordinate map is supplied when pulling back the form.
    A product source retains its independent factors until discretisation.
    """
    return nodes.MappedSpace(reference_space, target, law)


def tensor_product(
    left: nodes.AbstractSpace,
    /,
    right: nodes.AbstractSpace,
    *others: nodes.AbstractSpace,
) -> nodes.AbstractSpace:
    """Take the ordered tensor product of two or more spaces."""
    if (
        isinstance(right, nodes.ValueSpace)
        and right.value_shape == ()
        and right.scalar_type == left.scalar_type
        and len(others) == 0
    ):
        return left

    if (
        isinstance(left, nodes.MappedSpace)
        and isinstance(right, nodes.ValueSpace)
        and len(others) == 0
        and (left.value_shape == () or right.value_shape == ())
    ):
        reference = nodes.TensorProductSpace((left.reference_space, right))
        return mapped_space(reference, left.domain, left.law)

    return nodes.TensorProductSpace((left, right, *others))


def trivial_conjugation(space: nodes.AbstractSpace) -> bool:
    return space.scalar_type == "real" and all(
        trivial_conjugation(member)
        for slot in space.argument_spaces
        for member in argument_leaves(slot)
    )


def conjugate_space(space: nodes.AbstractSpace) -> nodes.AbstractSpace:
    if isinstance(space, nodes.ConjugateSpace):
        return space.space

    if trivial_conjugation(space):
        return space

    return nodes.ConjugateSpace(space)


def dual_space(
    space: types.Argument[nodes.AbstractSpace],
) -> types.Argument[nodes.AbstractSpace]:
    return space.space if isinstance(space, nodes.DualSpace) else nodes.DualSpace(space)


@overload
def conjugated(S: nodes.AbstractSpace) -> nodes.AbstractSpace: ...
@overload
def conjugated(
    S: tuple[types.Argument[nodes.AbstractSpace], ...],
) -> tuple[types.Argument[nodes.AbstractSpace], ...]: ...
def conjugated(
    S: types.Argument[nodes.AbstractSpace],
) -> types.Argument[nodes.AbstractSpace]:
    # The conjugate of an argument space, so that conjugating twice gives the space back.
    return map_argument(conjugate_space, S)
