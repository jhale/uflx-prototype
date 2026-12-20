# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

"""Symbolic Basix basis functions and derivative table indexing."""

from itertools import product
from typing import final

import basix
import numpy as np
from basix.finite_element import FiniteElement
from typing_extensions import override

from uflx import nodes, types

from .spaces import BasixSpace


@final
class BasixBasis(nodes.AbstractExpression):
    """The unblocked basis of one cell, extended by zero on other cell slots."""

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
        return self.space.element_data[self.cell_slot].native

    @property
    def value_shape(self) -> tuple[int, ...]:
        return (self.element.dim, *self.element.value_shape)


def derivative_rows(dimension: int, order: int) -> tuple[int, ...]:
    """Return Basix row indices in the order of a dense derivative tensor."""
    return tuple(
        basix.index(*(axes.count(d) for d in range(dimension)))
        for axes in product(range(dimension), repeat=order)
    )
