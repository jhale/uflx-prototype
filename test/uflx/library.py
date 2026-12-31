# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Concrete library data for testing UFLx extension contracts."""

from typing import final

from uflx.nodes import AbstractExpression, AbstractExtent


@final
class RuntimeExtent(AbstractExtent):
    identifier = "toy.RuntimeExtent"
    # The extent of the cut cell example, known only at assembly.
    label: str


@final
class RuntimeArray(AbstractExpression):
    identifier = "toy.RuntimeArray"
    is_pointwise = False
    # A kernel input of the cut cell example, such as quadrature data.
    label: str
    _value_shape: tuple
    free_indices = ()
    argument_spaces = ()
    domain = None
    scalar_type = "real"

    @property
    def value_shape(self):
        return self._value_shape


def runtime_extent(label):
    return RuntimeExtent(label)


def runtime_array(label, value_shape):
    return RuntimeArray(label, tuple(value_shape))
