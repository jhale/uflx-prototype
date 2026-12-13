# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Symbolic interpolation using library basis data and core mapping operations."""

from collections.abc import Callable
from typing import final

import numpy as np

from uflx import nodes, protocols
from uflx.geometry import domain_map, pull_back, push_forward
from uflx.nodes import value
from uflx.tensors import component_tensor, index, index_sum, tensor
from uflx_extensions.literals import table
from uflx_extensions.quadrature import evaluate_at_points

from ._layout import take_entries
from .basis import BasixBasis
from .spaces import BasixSpace, as_basix_space


@final
class Interpolate(nodes.AbstractExpression):
    """Reference components of a mapped interpolant, expanded on a selected cell."""

    identifier = "uflx_basix.Interpolate"
    is_terminal = False
    is_pointwise = False
    requires_matching_domains = False

    expression: nodes.AbstractExpression = value()
    space: protocols.MappedFunctionSpace
    linear_in = ((expression,),)

    @property
    def domain(self):
        return self.space.domain.topology

    @property
    def value_shape(self):
        return self.space.reference_space.value_shape

    @property
    def scalar_type(self):
        return self.space.reference_space.scalar_type

    @property
    def _basix_reference_space(self) -> BasixSpace:
        reference = as_basix_space(self.space.reference_space)
        if reference is None or self.space.law != reference.law:
            raise ValueError("physical interpolation requires the Basix element mapping law")
        return reference

    def _validate(self):
        reference = self._basix_reference_space
        if self.expression.argument_spaces:
            raise ValueError("function inputs must be empty")
        if self.expression.scalar_type != self.scalar_type:
            raise ValueError("input and target scalar types must match")
        mesh = self.space.domain
        if self.expression.domain not in (None, mesh, mesh.ambient_domain):
            raise ValueError("input domain must match the target mesh or its ambient domain")
        if self.expression.value_shape != self.space.value_shape:
            raise ValueError("input and physical target value shapes must match")
        if any(element.interpolation_nderivs for element in reference.elements):
            raise NotImplementedError("interpolation with derivative DOFs is not supported")

    def expand_pullback(
        self,
        mapping: nodes.DomainMap | nodes.CellMap | nodes.SideMap,
        _pull_back_operand: Callable[[nodes.AbstractExpression], nodes.AbstractExpression],
    ) -> nodes.AbstractExpression | None:
        if not isinstance(mapping, nodes.CellMap):
            return None
        physical_cell = self.space.domain[mapping.cell_slot]
        space = self._basix_reference_space[mapping.cell_slot]
        source = self.expression
        if source.domain == self.space.domain.ambient_domain:
            ambient_map = domain_map(
                physical_cell.source, physical_cell.parameterisation, source.domain
            )
            source = pull_back(source, ambient_map)
        else:
            source = pull_back(source, physical_cell)
        return _interpolate_cell(source, space, physical_cell)


def interpolate(
    f: nodes.AbstractExpression, V: protocols.MappedFunctionSpace
) -> nodes.AbstractExpression:
    """Interpolate a mesh, ambient, or domain-independent expression into a mapped Basix space.

    A symmetric blocked target takes the lower triangle of the physical input.
    """
    return push_forward(Interpolate(f, V), V.domain, V.law)


def _interpolate_cell(f, V: BasixSpace, cell: nodes.CellMap):
    block = V.block_space
    if block.coefficient_shape == block.value_shape:
        return _interpolate_components(f, V, cell)

    values = tensor(tuple(f[entry] for entry in block.independent_components()))
    interpolated = _interpolate_components(values, V, cell)
    return take_entries(interpolated, V.block_components)


def _interpolate_components(f, V: BasixSpace, cell: nodes.CellMap):
    basis = BasixBasis(V, 0)
    E = basis.element
    a = index(("interpolate", f, basis, "dof"))

    def axes(role, shape):
        return tuple(index(("interpolate", f, basis, role, k)) for k in range(len(shape)))

    blocks = axes("block", V.block_space.coefficient_shape)
    physical = axes("physical", E.value_shape)
    reference = axes("reference", E.value_shape)

    # Basix columns run over points within each value component.
    weights = E.interpolation_matrix.reshape(E.dim, *E.value_shape, len(E.points))
    q = index(("interpolate", f, basis, "point"))
    weights_at_q = table(np.moveaxis(weights, -1, 0))[q]

    weights_at_q = pull_back(push_forward(weights_at_q, cell.target, V.law.dual()), cell)

    pairing = index_sum(weights_at_q[(a, *physical)] * f[(*blocks, *physical)], physical)

    samples = evaluate_at_points(pairing, E.points, q)
    dofs = index_sum(samples, (q,))

    return component_tensor(index_sum(dofs * basis[(a, *reference)], (a,)), (*blocks, *reference))
