# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

"""Symbolic Basix basis functions and derivative table indexing."""

from collections.abc import Iterator
from itertools import product
from typing import cast, final

import basix
import numpy as np
from basix.finite_element import FiniteElement
from typing_extensions import override

from uflx import nodes, types

from ._layout import split_value
from .cells import BasixCell
from .spaces import BasixSpace


@final
class BasixBasis(nodes.AbstractExpression):
    """The native basis of one cell, extended by zero on other cell slots."""

    identifier = "uflx_basix.BasixBasis"
    is_terminal = True
    is_pointwise = False
    requires_matching_domains = False

    space: BasixSpace
    cell_slot: int

    scalar_type = types.ScalarType.real

    @override
    def _validate(self) -> None:
        if type(self.cell_slot) is not int:
            raise TypeError("cell slot must be an integer")

        if not 0 <= self.cell_slot < len(self.space.element_data):
            raise ValueError("basis slot is outside the space")

    @property
    def domain(self) -> types.FieldDomain:
        return self.space.domain

    @property
    def element(self) -> FiniteElement[np.float32] | FiniteElement[np.float64]:
        return self.space.elements[self.cell_slot]

    @property
    def value_shape(self) -> tuple[int, ...]:
        return (self.element.dim, *self.element.value_shape)


def derivative_rows(dimension: int, order: int) -> tuple[int, ...]:
    """Return Basix row indices in the order of a dense derivative tensor."""
    return tuple(
        basix.index(*(axes.count(d) for d in range(dimension)))
        for axes in product(range(dimension), repeat=order)
    )


def _fixed(n: types.Extent) -> int:
    if not isinstance(n, int):
        raise ValueError("Expected fixed finite element dimensions")
    return n


def _factors(
    field: nodes.Function, factorise: bool
) -> tuple[tuple[BasixSpace, ...], tuple[int, ...]]:
    """Reference basis in the field's own DOF order."""
    if field.scalar_type != "real":
        raise ValueError("Expected a real field")
    leaves, value = split_value(field.space)
    shape = () if value is None else tuple(map(_fixed, value.value_shape))
    if not leaves or not all(isinstance(s, BasixSpace) for s in leaves):
        raise ValueError("Expected Basix factors")
    factors = cast(tuple[BasixSpace, ...], leaves)
    if any(s.value_shape for s in (factors if shape else factors[:-1])):
        raise ValueError("Expected scalar leading factors")
    if len(factors) > 1:
        return factors, shape
    (space,) = factors
    if len(space.element_data) != 1:
        raise ValueError("Expected a real Basix field on one cell type")
    if factorise and (elements := space.element_data[0].tensor_factors):
        domain = space.domain
        cell = domain.cell_types[0] if isinstance(domain, nodes.AbstractTopology) else domain
        if not isinstance(cell, BasixCell):
            raise ValueError("Expected a Basix cell")
        factors = tuple(
            BasixSpace(c, (e,), space.scalar_type)
            for c, e in zip(cell.factors, elements, strict=True)
        )
        return factors, shape
    return (space,), shape


def _gradient_base(node: nodes.AbstractExpression) -> nodes.AbstractExpression:
    while isinstance(node, nodes.Gradient) and node.domain == node.expression.domain:
        node = node.expression
    return node


def _product_components(
    shape: tuple[int, ...], rank: int, dimension: int
) -> Iterator[tuple[tuple[int, ...], tuple[int, ...]]]:
    """Pair each value component with its derivative order on each interval."""
    for entry in product(*map(range, shape)):
        # For example, d_x d_y d_x of p(x) q(y) is p''(x) q'(y).
        directions = entry[rank:]
        yield entry[:rank], tuple(directions.count(k) for k in range(dimension))
