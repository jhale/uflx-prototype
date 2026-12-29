# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from typing import Literal, TypeGuard

from . import nodes, types
from .maps import pull_back
from .nodes import protocols
from .spaces import value_space


def create_mesh(
    coordinate_function: nodes.AbstractExpression,
    ambient_domain: nodes.CoordinateDomain | None = None,
) -> nodes.Mesh:
    """Infer a Euclidean ambient domain from a fixed-length coordinate vector."""
    if ambient_domain is None:
        shape = coordinate_function.value_shape
        if len(shape) != 1 or not isinstance(shape[0], int):
            raise ValueError("mesh coordinates require a vector of fixed length")

        ambient_domain = value_space(shape)

    return nodes.Mesh(coordinate_function, ambient_domain)


def transformation_law(
    variances: tuple[Literal["covariant", "contravariant"], ...], weight: int
) -> types.TransformationLaw:
    """Give the variance of each trailing tensor axis and the density weight."""
    if not isinstance(variances, tuple):
        raise TypeError("expected a tuple of variances")

    if any(v not in ("covariant", "contravariant") for v in variances):
        raise ValueError("unknown variance")

    if type(weight) is not int:
        raise TypeError("weight must be an integer")

    return variances, weight


composition = transformation_law((), 0)
covariant_piola = transformation_law(("covariant",), 0)
contravariant_piola = transformation_law(("contravariant",), 1)


def dual_law(law: types.TransformationLaw) -> types.TransformationLaw:
    """Reverse each variance and negate the density weight."""
    variances, weight = law
    return transformation_law(
        tuple("contravariant" if v == "covariant" else "covariant" for v in variances),
        -weight,
    )


def reference_value(
    expression: nodes.AbstractExpression, space: protocols.MappedFunctionSpace
) -> nodes.PullBack:
    """Read a physical field in the reference representation of a mapped space."""
    if not isinstance(space, nodes.AbstractSpace) or not isinstance(space.domain, nodes.Mesh):
        raise TypeError("expected a mapped function space")

    if expression.value_shape != space.value_shape:
        raise ValueError("physical value shape differs from the mapped space")

    return pull_back(expression, nodes.MeshMap(space.domain, space.law, False))


def push_forward(
    expression: nodes.AbstractExpression,
    mesh: nodes.Mesh,
    law: types.TransformationLaw,
) -> nodes.PullBack:
    """Transport a reference field to the physical mesh using the supplied law."""
    if not isinstance(expression, nodes.AbstractExpression):
        raise TypeError("push_forward requires an expression")

    return pull_back(expression, nodes.MeshMap(mesh, law, True))


def is_mesh_cell(m: types.Map) -> TypeGuard[nodes.CellMap]:
    """Whether a map selects a cell of a physical mesh."""
    return isinstance(m, nodes.CellMap) and isinstance(m.target, nodes.Mesh)


def coefficient_space(read: nodes.AbstractExpression) -> protocols.MappedFunctionSpace | None:
    """A matching pullback reads a mapped function's stored coefficients."""
    match read:
        case nodes.PullBack(nodes.Function(mapped_space=space), nodes.MeshMap(mesh, law, False)):
            if space is None or space.domain != mesh or space.law != law:
                return None

            return space
        case _:
            return None
