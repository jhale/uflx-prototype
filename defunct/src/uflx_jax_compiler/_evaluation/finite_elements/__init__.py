# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""JAX field evaluation, runtime tabulation and basis-table binding."""

try:
    import basix
except ModuleNotFoundError as error:
    if error.name != "basix":
        raise

    basix = None

    def as_basix_space(space):
        return None

else:
    from uflx_basix.basis import BasixBasis
    from uflx_basix.spaces import as_basix_space as as_basix_space


def is_basix_basis(node):
    return basix is not None and isinstance(node, BasixBasis)
