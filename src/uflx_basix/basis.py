# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

"""Symbolic Basix basis functions and derivative table indexing."""

from itertools import product
from typing import final

import basix

from uflx.nodes import AbstractExpression, ScalarType

from .spaces import BasixSpace


@final
class BasixBasis(AbstractExpression):
    """The unblocked basis of one cell, extended by zero on other cell slots."""

    identifier = "uflx_basix.BasixBasis"
    is_terminal = True
    is_pointwise = False
    requires_matching_domains = False
    value_fields = index_fields = labels = binding_fields = scope = commuting = ()

    space: BasixSpace
    cell_slot: int

    free_indices = ()
    argument_spaces = ()
    scalar_type = ScalarType.real

    def _validate(self):
        if type(self.cell_slot) is not int:
            raise TypeError("cell slot must be an integer")

        if self.space.cell is not None:
            if self.cell_slot != self.space.cell.cell_slot:
                raise ValueError("basis slot differs from the restricted space")
        elif not 0 <= self.cell_slot < len(self.space.element_data):
            raise ValueError("basis slot is outside the space")

    @property
    def domain(self):
        return self.space.topology

    @property
    def element(self):
        return self.space.element(0 if self.space.cell is not None else self.cell_slot)

    @property
    def value_shape(self):
        return (self.element.dim, *self.element.value_shape)


def derivative_rows(dimension: int, order: int) -> tuple[int, ...]:
    """Return Basix row indices in the order of a dense derivative tensor."""
    if order == 0:
        return (0,)

    return tuple(
        basix.index(*(axes.count(d) for d in range(dimension)))
        for axes in product(range(dimension), repeat=order)
    )
