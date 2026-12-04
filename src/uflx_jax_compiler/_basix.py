# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Optional Basix dependency and shared element predicates."""

import numpy as np

try:
    import basix
except ModuleNotFoundError as error:
    if error.name != "basix":
        raise
    basix = None
else:
    from uflx_basix.basis import BasixBasis
    from uflx_basix.spaces import as_basix_space


def basix_space(space):
    return as_basix_space(space) if basix is not None else None


def is_basix_basis(node):
    return basix is not None and isinstance(node, BasixBasis)


def vertex_p1_simplex(element):
    """Whether scalar DOFs are values at the reference simplex vertices, in order."""
    return (
        element.family == basix.ElementFamily.P
        and element.degree == 1
        and element.cell_type
        in (basix.CellType.interval, basix.CellType.triangle, basix.CellType.tetrahedron)
        and element.interpolation_is_identity
        and not element.dof_ordering
        and np.array_equal(element.points, basix.geometry(element.cell_type))
    )
