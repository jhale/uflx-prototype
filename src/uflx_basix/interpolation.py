# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Symbolic interpolation using library basis data and core mapping operations."""

import numpy as np

from uflx.geometry import domain_map, pull_back, push_forward, transformation_law
from uflx.nodes import AbstractExpression, CellMap, Function, MappedSpace, Mesh, PullBack
from uflx.tensors import component_tensor, index, index_sum

from ._literals import table
from .basis import BasixBasis
from .cells import BasixCell
from .evaluation import evaluate_at_points
from .spaces import BasixSpace


def interpolate(
    f: AbstractExpression,
    V: BasixSpace | MappedSpace,
    *,
    cell: CellMap | None = None,
) -> AbstractExpression:
    """Interpolate into the reference components of V on one cell."""
    if isinstance(V, MappedSpace):
        if not isinstance(V.reference_space, BasixSpace) or V.law != V.reference_space.law:
            raise ValueError("physical interpolation requires the Basix element mapping law")
        if len(V.mesh.topology.cell_types) != 1:
            raise ValueError("for multiple cells, use V.reference_space and pass cell=mesh[i]")
        if cell is not None:
            raise ValueError("the mapped target already supplies the physical cell")
        reference = interpolate(f, V.reference_space, cell=V.mesh[0])
        return push_forward(reference, V.mesh, V.law)
    if not isinstance(V, BasixSpace):
        raise ValueError("interpolation requires a Basix space")
    if f.argument_spaces:
        raise ValueError("function inputs must be empty")
    if f.scalar_type != V.scalar_type:
        raise ValueError("input and target scalar types must match")

    cell, target = _resolve_cell_and_target(f, V, cell)
    values = _pull_back_source(f, target, cell)
    result = _interpolate_cell(values, target, cell)
    if V.domain == cell.reference_cell:
        return pull_back(result, cell.topology[cell.cell_slot])
    return result


def _resolve_cell_and_target(
    f: AbstractExpression, V: BasixSpace, cell: CellMap | None
) -> tuple[CellMap, BasixSpace]:
    """Resolve the physical cell and bind the target space when required."""
    source_cell = None
    if isinstance(f, PullBack) and isinstance(f.map, CellMap) and isinstance(f.map.parent, Mesh):
        source_cell = f.map
    elif isinstance(f, Function) and isinstance(f.space, BasixSpace):
        source_cell = f.space.cell
    restrict_target = (
        V.cell is not None
        or source_cell is not None
        or (cell is not None and isinstance(V.domain, BasixCell))
    )
    for restriction in (V.cell, source_cell):
        if restriction is not None:
            if cell is not None and cell != restriction:
                raise ValueError("interpolation restrictions select different cells")
            cell = restriction

    if cell is None:
        mesh = f.domain
        if not isinstance(mesh, Mesh):
            raise ValueError("interpolation requires a physical mesh cell")
        if len(mesh.topology.cell_types) != 1:
            raise ValueError(
                "select a cell by restricting the target or field, or pass cell=mesh[i]"
            )
        cell = mesh[0]
    if not isinstance(cell, CellMap) or not isinstance(cell.parent, Mesh):
        raise ValueError("cell must be a physical mesh cell")

    if restrict_target:
        return cell, V.on_cell(cell)
    if V.domain != cell.topology:
        raise ValueError("the target space must be on the mesh topology")
    return cell, V


def _pull_back_source(f: AbstractExpression, V: BasixSpace, cell: CellMap) -> AbstractExpression:
    """Express the physical source values on the selected reference cell."""
    mesh = cell.parent
    K = cell.reference_cell
    if isinstance(f, Function) and isinstance(f.space, BasixSpace) and f.domain == mesh.topology:
        f = push_forward(f, mesh, f.space.law)
    law = V.law
    unmapped = len(V.value_shape) - len(law.variances)
    physical_shape = V.value_shape[:unmapped] + (mesh.ambient_domain.dimension,) * len(
        law.variances
    )
    if f.value_shape != physical_shape:
        raise ValueError("input and physical target value shapes must match")

    if f.domain == mesh.ambient_domain:
        return pull_back(f, domain_map(K, cell.parameterisation, mesh.ambient_domain))
    if f.domain in (None, mesh):
        return pull_back(f, cell)
    if V.cell is not None and f.domain == K:
        return f
    raise ValueError("input domain must match the mesh, its ambient domain or the selected cell")


def _interpolate_cell(f, V, cell):
    basis = BasixBasis(V, cell.cell_slot)
    E = basis.element
    if E.interpolation_nderivs:
        raise NotImplementedError("interpolation with derivative DOFs is not supported")

    # A DOF weight pairs with a field value, so its axes have the opposite variance.
    law = V.law
    dual_law = transformation_law(
        tuple("contravariant" if v == "covariant" else "covariant" for v in law.variances),
        -law.weight,
    )
    a = index(("interpolate", f, basis, "dof"))

    def axes(role, shape):
        return tuple(index(("interpolate", f, basis, role, k)) for k in range(len(shape)))

    blocks = axes("block", V.block_shape)
    physical = axes("physical", E.value_shape)
    reference = axes("reference", E.value_shape)

    # Basix columns run over points within each value component.
    weights = E.interpolation_matrix.reshape(E.dim, *E.value_shape, len(E.points))
    q = index(("interpolate", f, basis, "point"))
    weights_at_q = table(np.moveaxis(weights, -1, 0))[q]

    directions = push_forward(weights_at_q, cell.parent, dual_law)
    physical_weights = pull_back(directions, cell)

    pairing = index_sum(physical_weights[(a, *physical)] * f[(*blocks, *physical)], physical)
    samples = evaluate_at_points(pairing, E.points, q, cell=cell.reference_cell)
    dofs = index_sum(samples, (q,))

    return component_tensor(index_sum(dofs * basis[(a, *reference)], (a,)), (*blocks, *reference))
