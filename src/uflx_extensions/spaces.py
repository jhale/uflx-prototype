# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

"""Domain-independent spaces for symbolic values."""

from typing import final

from uflx.nodes import AbstractFunctionSpace, ScalarType


@final
class RealScalarSpace(AbstractFunctionSpace):
    """Space of domain-independent real scalars."""

    identifier = "uflx_basix.RealScalarSpace"
    domain = None
    value_shape = ()
    argument_spaces = ()
    scalar_type = ScalarType.real


def real_scalar_space() -> RealScalarSpace:
    """Return the space of spatially constant real scalars."""
    return RealScalarSpace()
