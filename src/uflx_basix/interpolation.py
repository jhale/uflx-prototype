# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Symbolic interpolation using library basis data and core mapping operations."""

from typing import final

import numpy as np

from uflx.geometry import domain_map, pull_back, push_forward, transformation_law
from uflx.nodes import (
    AbstractExpression,
    CellMap,
    Function,
    MappedSpace,
    Mesh,
    PullBack,
)
from uflx.tensors import component_tensor, index, index_sum
from uflx_extensions.literals import table
from uflx_extensions.quadrature import _sample_on_cell

from .basis import BasixBasis
from .spaces import BasixSpace


@final
class Interpolate(AbstractExpression):
    """Reference components of a mapped interpolant, expanded on a selected cell."""

    identifier = "uflx_basix.Interpolate"
    is_terminal = False
    is_pointwise = False
    requires_matching_domains = False
    value_fields = commuting = ("expression",)
    index_fields = labels = binding_fields = scope = ()
    argument_spaces = ()

    expression: AbstractExpression
    space: MappedSpace

    @property
    def domain(self):
        return self.space.mesh.topology

    @property
    def value_shape(self):
        return self.space.reference_space.value_shape

    @property
    def free_indices(self):
        return self.expression.free_indices

    @property
    def scalar_type(self):
        return self.space.scalar_type

    def _validate(self):
        reference = self.space.reference_space
        if not isinstance(reference, BasixSpace) or self.space.law != reference.law:
            raise ValueError("physical interpolation requires the Basix element mapping law")
        if self.expression.argument_spaces:
            raise ValueError("function inputs must be empty")
        if self.expression.scalar_type != self.scalar_type:
            raise ValueError("input and target scalar types must match")
        if self.expression.value_shape != self.space.value_shape:
            raise ValueError("input and physical target value shapes must match")
        mesh = self.space.mesh
        if self.expression.domain not in (None, mesh, mesh.ambient_domain):
            if len(self.domain.cell_types) != 1 or self.expression.domain != mesh[0].reference_cell:
                raise ValueError("input domain must match the target mesh or its ambient domain")
            f = self.expression
            if (
                isinstance(f, PullBack)
                and isinstance(f.map, CellMap)
                and isinstance(f.map.parent, Mesh)
            ):
                source_cell = f.map
            elif isinstance(f, Function) and isinstance(f.space, BasixSpace):
                source_cell = f.space.cell
            else:
                source_cell = None
            if source_cell is not None and source_cell != mesh[0]:
                raise ValueError("interpolation source and target select different cells")
        if any(element.interpolation_nderivs for element in reference.elements):
            raise NotImplementedError("interpolation with derivative DOFs is not supported")

    def _pull_back_on_cell(self, cell: CellMap, /) -> AbstractExpression:
        physical_cell = self.space.mesh[cell.cell_slot]
        space = self.space.reference_space[cell.cell_slot]
        source = self.expression
        if source.domain == self.space.mesh.ambient_domain:
            mapping = domain_map(
                physical_cell.reference_cell, physical_cell.parameterisation, source.domain
            )
            source = pull_back(source, mapping)
        elif source.domain in (None, self.space.mesh):
            source = pull_back(source, physical_cell)
        return _interpolate_cell(source, space, physical_cell)


def interpolate(f: AbstractExpression, V: MappedSpace) -> AbstractExpression:
    """Interpolate a field into a mapped Basix space on its physical mesh."""
    if not isinstance(V, MappedSpace):
        raise TypeError("interpolation requires a mapped Basix space")
    return push_forward(Interpolate(_as_physical_field(f, V.mesh), V), V.mesh, V.law)


def _as_physical_field(f, mesh):
    if isinstance(f, Function) and isinstance(f.space, BasixSpace) and f.domain == mesh.topology:
        return push_forward(f, mesh, f.space.law)
    return f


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
