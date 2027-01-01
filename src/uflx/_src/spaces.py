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
from .nodes.spaces import unconjugated_space


def function_space(
    label: types.Construction,
    domain: types.SpatialDomain | nodes.DisjointUnion,
    values: nodes.EuclideanSpace | nodes.Image,
) -> nodes.FunctionSpace:
    """Declare fields on a domain with the given pointwise value space."""
    return nodes.FunctionSpace(label, domain, values)


def image(E: nodes.Operator) -> nodes.Image:
    """Declare the range of a unary linear operator.

    The result lives on the domain of E. For a spatially constant
    expansion, give E an explicit function space as its target.
    """
    return nodes.Image(E)


def coordinate_space(space: nodes.AbstractSpace) -> nodes.EuclideanSpace:
    """Return the independent coordinates of a Euclidean space or a linear image."""
    match space:
        case nodes.EuclideanSpace():
            return space
        case nodes.Image(
            domain=None, expansion=nodes.Operator(argument_spaces=(nodes.EuclideanSpace() as X,))
        ):
            return X
        case _:
            raise ValueError(
                "Expected a Euclidean space or a domain-free image with Euclidean coordinates"
            )


def expansion(space: nodes.FunctionSpace | nodes.Image) -> nodes.Operator:
    """Return the defining operator of an image or the identity on a field space."""
    from .forms import operator, variable

    match space:
        case nodes.Image(E):
            return E
        case nodes.FunctionSpace():
            u = variable("u", space)
            return operator(u, u)
        case _:
            raise TypeError("Expected a function space or an image")


def transport(space: object) -> tuple[nodes.AbstractSpace, types.TransformationLaw] | None:
    """Return the reference space and law for a direct transport by an inverse parametrisation."""
    space = unconjugated_space(space)
    if not isinstance(space, nodes.Image):
        return None

    match space.expansion.opened:
        case nodes.PullBack(nodes.Variable(space=reference) as w, nodes.InverseMap(), law), (
            argument,
        ) if w is argument and reference.domain is not None:
            return reference, law
        case _:
            return None


def euclidean_space(
    *shape: types.Extent,
    scalar_type: types.NumericalScalarType = "real",
) -> nodes.EuclideanSpace:
    """Declare a real or complex coordinate space with one extent per axis.

    With no axes the space contains scalars. A single zero extent gives
    the zero-dimensional space. Extents can be fixed or supplied at runtime.

    >>> from uflx.spaces import euclidean_space
    >>> euclidean_space().value_shape
    ()
    >>> euclidean_space(0).value_shape
    (0,)
    >>> euclidean_space(3, 3).value_shape
    (3, 3)
    >>> euclidean_space(3, scalar_type="complex").scalar_type
    'complex'
    """
    return nodes.EuclideanSpace(shape, scalar_type)


def _fixed(shape: tuple[types.Extent, ...]) -> TypeGuard[tuple[int, ...]]:
    return all(isinstance(n, int) for n in shape)


@cached
def fixed_shape(space: nodes.EuclideanSpace) -> tuple[int, ...]:
    """Require concrete sizes only for operations that enumerate entries."""
    shape = space.value_shape
    if not _fixed(shape):
        raise ValueError("enumerating components requires fixed extents")

    return shape


def tensor_product_space(
    left: nodes.AbstractSpace,
    /,
    right: nodes.AbstractSpace,
    *others: nodes.AbstractSpace,
) -> nodes.AbstractSpace:
    """Take the ordered tensor product of two or more spaces."""
    if (
        isinstance(right, nodes.EuclideanSpace)
        and right.value_shape == ()
        and right.scalar_type == left.scalar_type
        and len(others) == 0
    ):
        return left

    if (
        isinstance(left, nodes.Image)
        and isinstance(right, nodes.EuclideanSpace)
        and len(others) == 0
        and (left.value_shape == () or right.value_shape == ())
        and (mapping := transport(left)) is not None
    ):
        from .forms import operator, variable
        from .maps import inverse, pull_back

        # Apply the law once to the whole field, including the new components.
        reference, law = mapping
        target = left.domain
        assert isinstance(target, nodes.Domain | nodes.ParametrisedDomain)
        w = variable("w", nodes.TensorProductSpace((reference, right)))
        T = operator(pull_back(w, inverse(target), law), w)
        return image(T)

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
    target = euclidean_space(scalar_type=scalar)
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
