# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

"""Domain-independent spaces for symbolic values."""

from typing import Literal, final

from uflx.nodes import AbstractFunctionSpace, ScalarType


@final
class RealScalarSpace(AbstractFunctionSpace):
    """Space of domain-independent real scalars."""

    identifier = "uflx_basix.RealScalarSpace"
    value_fields = index_fields = labels = binding_fields = scope = ()

    @property
    def domain(self) -> None:
        return None

    @property
    def value_shape(self) -> tuple[()]:
        return ()

    @property
    def argument_spaces(self) -> tuple[()]:
        return ()

    @property
    def scalar_type(self) -> Literal["real"]:
        return ScalarType.real


def real_scalar_space() -> RealScalarSpace:
    """Return the space of spatially constant real scalars."""
    return RealScalarSpace()
