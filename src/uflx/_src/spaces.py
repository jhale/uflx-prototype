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
from .nodes.mapped import transport


def function_space(
    label: types.Construction,
    domain: types.SpatialDomain | nodes.DisjointUnion,
    definition: nodes.ValueSpace | nodes.Operator,
) -> nodes.FunctionSpace:
    """Declare fields with given values or the image of a linear expansion.

    The domain also specifies where a spatially constant expansion lives.
    """
    return nodes.FunctionSpace(label, domain, definition)


def expansion(space: nodes.FunctionSpace) -> nodes.Operator:
    """Return the defining linear operator, or the identity for a declared field space."""
    from .forms import operator, variable

    if not isinstance(space, nodes.FunctionSpace):
        raise TypeError("Expected a function space")

    if isinstance(space.definition, nodes.Operator):
        return space.definition

    u = variable(space, "u")
    return operator(u, u)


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
        isinstance(left, nodes.FunctionSpace)
        and isinstance(right, nodes.ValueSpace)
        and len(others) == 0
        and (left.value_shape == () or right.value_shape == ())
        and (mapping := transport(left)) is not None
    ):
        from .forms import operator, variable
        from .transformations import push_forward

        # Apply the law once to the whole field, including the new components.
        reference, law = mapping
        target = left.domain
        assert isinstance(
            target, nodes.Domain | nodes.ParametrisedDomain | nodes.AbstractReferenceCell
        )
        w = variable(nodes.TensorProductSpace((reference, right)), "w")
        T = operator(push_forward(w, target, law), w)
        return function_space(left.label, target, T)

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


def linear_map_space(
    source: types.Argument[nodes.AbstractSpace], target: nodes.AbstractSpace
) -> nodes.LinearMapSpace:
    """Declare linear maps from source to target. A tuple is one mixed input."""
    return nodes.LinearMapSpace(source, target)


def dual_space(
    space: types.Argument[nodes.AbstractSpace],
) -> types.Argument[nodes.AbstractSpace]:
    """Return the space of scalar functionals, identifying the double dual with its source.

    Over complex scalars the dual consists of antilinear functionals, represented
    as linear maps on the conjugate space.
    """
    from .nodes.validation import product_scalar_type

    scalar = product_scalar_type(space)
    target = value_space(scalar_type=scalar)
    if isinstance(space, nodes.LinearMapSpace) and space.target == target:
        return conjugated(space.source) if scalar == "complex" else space.source

    source = conjugated(space) if scalar == "complex" else space
    return linear_map_space(source, target)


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
