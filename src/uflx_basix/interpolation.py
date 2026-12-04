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
from uflx_extensions.literals import table
from uflx_extensions.quadrature import _sample_on_cell

from .basis import BasixBasis
from .cells import BasixCell
from .spaces import BasixSpace


def interpolate(f: AbstractExpression, V: BasixSpace | MappedSpace) -> AbstractExpression:
    """Interpolate into a physical mesh space or a reference-cell space.

    A mapped Basix space on a single-slot mesh returns a physical field on
    that mesh, using the element mapping law.

    Pass V[i] to select the reference space for a topology slot. A source on
    a single-slot mesh supplies its cell map. For a multi-slot mesh, pull
    back the source to the selected cell first. A cell-bound target can also
    supply the map, for example for a source on the ambient coordinate domain.

    With no cell map, the source values are interpreted as reference components.
    A reference-cell target returns reference components on that cell.
    """
    mapped = V if isinstance(V, MappedSpace) else None
    if isinstance(V, MappedSpace):
        reference = V.reference_space
        if not isinstance(reference, BasixSpace) or V.law != reference.law:
            raise ValueError("physical interpolation requires the Basix element mapping law")
        if len(V.mesh.topology.cell_types) != 1:
            raise ValueError("for a multi-slot mesh, use V.reference_space.on_cell(mesh[i])")
        V = reference.on_cell(V.mesh[0])

    if not isinstance(V, BasixSpace) or not isinstance(V.domain, BasixCell):
        raise ValueError("interpolation requires a reference-cell Basix space; use V[i]")
    if f.argument_spaces:
        raise ValueError("function inputs must be empty")
    if f.scalar_type != V.scalar_type:
        raise ValueError("input and target scalar types must match")

    cell = _interpolation_cell(f, V)
    if cell is None:
        if f.domain not in (None, V.domain):
            raise ValueError("interpolation needs a cell map for a physical source")
        if f.value_shape != V.value_shape:
            raise ValueError("input and reference target value shapes must match")
    else:
        if V.domain != cell.reference_cell:
            raise ValueError("the target reference cell must match the source cell")
        f = _pull_back_source(f, V, cell)

    if mapped is not None:
        # Reconstruct on the topology so the result can be transported to the mesh.
        result = _interpolate_cell(f, mapped.reference_space, cell)
        return push_forward(result, mapped.mesh, mapped.law)

    if V.cell is not None:
        V = BasixSpace(V.domain, V.element_data, V.scalar_type, V.block_shape)
    return _interpolate_cell(f, V, cell)


def _interpolation_cell(f: AbstractExpression, V: BasixSpace) -> CellMap | None:
    source_cell = None
    if isinstance(f, PullBack) and isinstance(f.map, CellMap) and isinstance(f.map.parent, Mesh):
        source_cell = f.map
    elif isinstance(f, Function) and isinstance(f.space, BasixSpace):
        source_cell = f.space.cell

    if V.cell is not None:
        if source_cell is not None and source_cell != V.cell:
            raise ValueError("interpolation source and target select different cells")
        return V.cell

    if source_cell is not None:
        return source_cell
    if isinstance(f.domain, Mesh):
        if len(f.domain.topology.cell_types) != 1:
            raise ValueError("select a cell by pulling back the source to a physical mesh cell")
        return f.domain[0]
    return None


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
    if f.domain == K:
        return f
    raise ValueError("input domain must match the mesh, its ambient domain or the selected cell")


def _interpolate_cell(f, V, cell):
    basis = BasixBasis(V, 0)
    E = basis.element
    if E.interpolation_nderivs:
        raise NotImplementedError("interpolation with derivative DOFs is not supported")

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

    if cell is not None:
        # A DOF weight pairs with a field value, so its axes have the opposite variance.
        law = V.law
        dual_law = transformation_law(
            tuple("contravariant" if v == "covariant" else "covariant" for v in law.variances),
            -law.weight,
        )
        weights_at_q = pull_back(push_forward(weights_at_q, cell.parent, dual_law), cell)

    pairing = index_sum(weights_at_q[(a, *physical)] * f[(*blocks, *physical)], physical)

    reference_cell = cell.reference_cell if cell is not None else V.domain
    samples = _sample_on_cell(pairing, E.points, q, reference_cell)
    dofs = index_sum(samples, (q,))

    return component_tensor(index_sum(dofs * basis[(a, *reference)], (a,)), (*blocks, *reference))
