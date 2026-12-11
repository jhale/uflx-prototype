# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Structural construction checks, in the order of the language chapters."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..typing import Argument, NumericalScalarType
from .arguments import argument_pairs
from .scalar_types import dtype_kind

if TYPE_CHECKING:
    from ..typing.nodes import IndexEntry
    from .expressions import AbstractExpression
    from .forms import Function
    from .indices import AbstractExtent, Index
    from .spaces import AbstractFunctionSpace


def extent(n: int | AbstractExtent) -> None:
    if type(n) is bool:
        raise TypeError("extent requires an exact integer")
    if isinstance(n, int) and n < 0:
        raise ValueError("extent must be nonnegative")


def merge_indices(
    *groups: tuple[tuple[Index, int | AbstractExtent], ...],
) -> tuple[tuple[Index, int | AbstractExtent], ...]:
    out: dict[Index, int | AbstractExtent] = {}
    for group in groups:
        for index, extent in group:
            if out.setdefault(index, extent) != extent:
                raise ValueError("one index has inconsistent extents")
    return tuple(out.items())


def free_indices_for_entry(
    entry: IndexEntry, extent: int | AbstractExtent
) -> tuple[tuple[Index, int | AbstractExtent], ...]:
    """Validate one axis selection and return the free indices it contributes."""
    from . import AbstractExpression, Index, Indexed

    match entry:
        case bool():
            raise TypeError("index requires an exact integer")
        case int():
            if entry < 0 or (isinstance(extent, int) and entry >= extent):
                raise IndexError("integer entry is outside the axis")
            return ()
        case Index():
            return ((entry, extent),)
        case AbstractExpression(value_shape=()):
            array = entry.expression if isinstance(entry, Indexed) else entry
            if (
                not array.is_terminal
                or array.domain is not None
                or array.argument_spaces != ()
                or array.free_indices != ()
                or array.dtype is None
                or dtype_kind(array.dtype) not in "iu"
            ):
                raise TypeError("expected an integer array input as a selector")
            return entry.free_indices
        case _:
            raise TypeError("expected a scalar integer array entry as a selector")


def index_entry_free_indices(
    shape: tuple[int | AbstractExtent, ...], indices: tuple[IndexEntry, ...]
) -> tuple[tuple[Index, int | AbstractExtent], ...]:
    """Validate full indexing and collect direct free indices before selector free indices."""
    from .indices import Index

    if len(indices) != len(shape):
        raise IndexError("entries must cover exactly the rank")
    direct: list[tuple[Index, int | AbstractExtent]] = []
    gathered: list[tuple[Index, int | AbstractExtent]] = []
    for entry, extent in zip(indices, shape, strict=True):
        group = direct if isinstance(entry, Index) else gathered
        group.extend(free_indices_for_entry(entry, extent))
    return (*direct, *gathered)


def product_scalar_type(space: Argument[AbstractFunctionSpace]) -> NumericalScalarType:
    """Return the common scalar type of a space or a nested product of spaces."""
    if not isinstance(space, tuple):
        return space.scalar_type
    if len(space) < 2:
        raise ValueError("a product needs at least two members")
    types: set[NumericalScalarType] = {product_scalar_type(member) for member in space}
    if len(types) != 1:
        raise ValueError("a product requires one scalar type")
    return types.pop()


def admissible(
    V: Argument[AbstractFunctionSpace],
    value: Argument[AbstractExpression],
    *,
    pointwise_parameters: bool = False,
) -> None:
    from . import EuclideanSpace, ScalarType, SymmetricSpace

    for space, member in argument_pairs(V, value):
        if member.value_shape != space.value_shape:
            raise ValueError("argument value shape does not match")
        if member.argument_spaces != space.argument_spaces:
            raise ValueError("argument spaces do not match")
        if member.scalar_type not in (ScalarType.real, space.scalar_type):
            raise ValueError("argument scalar type does not match")
        if member.domain not in (None, space.domain) and not (
            pointwise_parameters and isinstance(space, EuclideanSpace | SymmetricSpace)
        ):
            raise ValueError("argument domain does not match")


def require_pointwise_dependence(body: AbstractExpression, parameters: frozenset[Function]) -> None:
    """A field may replace a parameter only where the law uses its point value."""
    from ..algorithms.occurrence import occurs
    from ..algorithms.traversal import walk
    from ..passes.derivatives import apply_derivatives
    from .calculus import DirectionalDerivative
    from .structure import value_operands

    for node in walk((body,), lambda n: value_operands(n) if n.is_pointwise else ()):
        if node.is_pointwise or node in parameters or not any(occurs(p, node) for p in parameters):
            continue
        if isinstance(node, DirectionalDerivative):
            # D13 resolves the inner binder before its dependence is tested.
            require_pointwise_dependence(apply_derivatives(node), parameters)
        else:
            raise ValueError("field-valued parameters require a pointwise material law")
