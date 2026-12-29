# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Symbolic interpolation using library basis data and core mapping operations."""

from typing import final

import numpy as np

from uflx import extension, nodes, protocols, types
from uflx.extension import value
from uflx.geometry import (
    domain_map,
    dual_law,
    jacobian,
    pull_back,
    push_forward,
    transform_components,
)
from uflx.tensors import component_tensor, index, index_sum
from uflx_extensions.literals import table
from uflx_extensions.quadrature import evaluate_at_points

from ._layout import reference_space
from .basis import BasixBasis
from .spaces import BasixSpace, element_and_value


@final
class Interpolate(extension.AbstractExpression):
    """Defer interpolation until a chart or a cell slot is selected."""

    identifier = "uflx_basix.Interpolate"
    is_pointwise = False

    expression: nodes.AbstractExpression = value()
    space: nodes.AbstractSpace
    linear_in = ((expression,),)

    @property
    def _result_space(self) -> nodes.AbstractSpace:
        # Only mesh interpolation has already moved to reference coordinates.
        if isinstance(self.space.domain, nodes.Mesh):
            return reference_space(self.space)

        return self.space

    @property
    def domain(self):
        return self._result_space.domain

    @property
    def value_shape(self):
        return self._result_space.value_shape

    @property
    def scalar_type(self):
        return self.space.scalar_type

    @property
    def _basix_reference_space(self) -> BasixSpace:
        if not isinstance(self.space, protocols.MappedFunctionSpace):
            raise TypeError("Expected a mapped interpolation space")

        reference, _ = element_and_value(self.space.reference_space)
        if reference is None or self.space.law != reference.law:
            raise ValueError("physical interpolation requires the Basix element mapping law")

        return reference

    def _validate(self):
        if self.expression.argument_spaces:
            raise ValueError("function inputs must be empty")

        if self.expression.scalar_type != self.scalar_type:
            raise ValueError("input and target scalar types must match")

        domain = self.space.domain
        match domain:
            case nodes.Domain():
                if self.expression.domain not in (None, domain):
                    raise ValueError("input domain must match the interpolation target")
            case nodes.Mesh():
                if self.expression.domain not in (None, domain, domain.ambient_domain):
                    raise ValueError(
                        "input domain must match the target mesh or its ambient domain"
                    )

                if any(e.interpolation_nderivs for e in self._basix_reference_space.elements):
                    raise NotImplementedError("interpolation with derivative DOFs is not supported")
            case _:
                raise TypeError("Expected a named or mapped interpolation space")

        if self.expression.value_shape != self.space.value_shape:
            raise ValueError("input and physical target value shapes must match")

    def expand_pullback(self, mapping: types.Map) -> nodes.AbstractExpression | None:
        if not isinstance(mapping, nodes.CellMap):
            return None

        return self.on_cell(mapping.cell_slot)

    def on_cell(self, slot: int) -> nodes.AbstractExpression:
        mesh = self.space.domain
        if not isinstance(mesh, nodes.Mesh):
            raise TypeError("Use pull_back to select a chart on a named domain")

        physical_cell = mesh[slot]
        space = self._basix_reference_space[slot]
        source = self.expression

        if source.domain == mesh.ambient_domain:
            ambient_map = domain_map(
                physical_cell.source, physical_cell.parameterisation, mesh.ambient_domain
            )
            source = pull_back(source, ambient_map)
        else:
            source = pull_back(source, physical_cell)

        return _interpolate_cell(source, space, physical_cell)


def interpolate(f: nodes.AbstractExpression, V: nodes.AbstractSpace) -> nodes.AbstractExpression:
    """Interpolate into a named space or a mapped Basix space.

    A shared DOF takes its last value entry in row-major order.
    """
    if isinstance(V.domain, nodes.Domain):
        return Interpolate(f, V)

    if not isinstance(V, protocols.MappedFunctionSpace):
        raise TypeError("Expected a named or mapped interpolation space")

    local = Interpolate(f, V)

    # Only a packed field needs to defer sampling until a cell is selected.
    reference = local.on_cell(0) if isinstance(local.domain, nodes.AbstractReferenceCell) else local
    return push_forward(reference, V.domain, V.law)


def _interpolate_cell(f, V: BasixSpace, cell: nodes.CellMap | None = None):
    basis = BasixBasis(V, 0)
    E = basis.element
    a = index(("interpolate", f, basis, "dof"))

    def axes(role, shape):
        return tuple(index(("interpolate", f, basis, role, k)) for k in range(len(shape)))

    blocks = axes("block", () if E.value_shape else f.value_shape)
    physical = axes("physical", E.value_shape)
    reference = axes("reference", E.value_shape)

    # Basix columns run over points within each value component.
    weights = E.interpolation_matrix.reshape(E.dim, *E.value_shape, len(E.points))
    q = index(("interpolate", f, basis, "point"))
    weights_at_q = table(np.moveaxis(weights, -1, 0))[q]

    if cell is not None:
        assert isinstance(cell.target, nodes.Mesh)
        weights_at_q = transform_components(weights_at_q, dual_law(V.law), jacobian(cell))

    pairing = index_sum(weights_at_q[(a, *physical)] * f[(*blocks, *physical)], *physical)

    samples = pairing if pairing.domain is None else evaluate_at_points(pairing, E.points, q)
    dofs = index_sum(samples, q)

    return component_tensor(index_sum(dofs * basis[(a, *reference)], a), *blocks, *reference)
