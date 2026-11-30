# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Example operations used by the extension and JAX backend tests."""

from uflx_extensions.external_operators import AbstractOperation, output_type


class Energy(AbstractOperation):
    identifier = "test.Energy"
    value_fields = index_fields = labels = binding_fields = scope = ()

    def output_type(self, operands):
        if len(operands) != 2:
            raise ValueError("expected two operands")
        return output_type((), "real", None)

    def jvp_operator(self):
        return EnergyTangent()


class EnergyTangent(AbstractOperation):
    identifier = "test.EnergyTangent"
    value_fields = index_fields = labels = binding_fields = scope = ()

    def output_type(self, operands):
        if len(operands) != 4:
            raise ValueError("expected two points and two directions")
        return output_type((), "real", None)
