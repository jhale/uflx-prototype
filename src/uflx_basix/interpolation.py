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
    ambient_domain,
    cell_coordinates,
    domain_map,
    jacobian,
    pull_back,
    transform_components,
)
from uflx.tensors import component_tensor, index, index_sum
from uflx_extensions.literals import table
from uflx_extensions.quadrature import evaluate_at_points

from .basis import BasixBasis
from .spaces import BasixSpace, element_and_value


@final
class Interpolate(extension.AbstractExpression):
    """Defer interpolation until a parametrised domain or a cell slot is selected."""

    identifier = "uflx_basix.Interpolate"
    is_pointwise = False

    expression: nodes.AbstractExpression = value()
    space: nodes.AbstractSpace
    linear_in = ((expression,),)

    @property
    def domain(self):
        return self.space.domain

    @property
    def value_shape(self):
        return self.space.value_shape

    @property
    def scalar_type(self):
        return self.space.scalar_type

    @property
    def _target(self) -> protocols.MappedFunctionSpace:
        if not isinstance(self.space, protocols.MappedFunctionSpace):
            raise ValueError("Expected a mapped Basix interpolation target")

        return self.space

    @property
    def _basix_reference_space(self) -> BasixSpace:
        reference, _ = element_and_value(self._target.reference_space)
        if reference is None:
            raise ValueError("Expected one Basix element for the interpolation target")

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
            case nodes.ParametrisedDomain():
                if self.expression.domain not in (None, domain, ambient_domain(domain)):
                    raise ValueError(
                        "input domain must match the target mesh or its ambient domain"
                    )

                if any(e.interpolation_nderivs for e in self._basix_reference_space.elements):
                    raise NotImplementedError("interpolation with derivative DOFs is not supported")
            case _:
                raise TypeError("Expected a named or mapped interpolation space")

        if self.expression.value_shape != self.space.value_shape:
            raise ValueError("input and physical target value shapes must match")

    def expand_pullback(
        self, mapping: nodes.DomainMap | nodes.Inclusion
    ) -> tuple[nodes.AbstractExpression, types.TransformationLaw] | None:
        if not isinstance(mapping, nodes.Inclusion) or mapping.target != self.domain:
            return None

        return self.on_cell(mapping.slot), self._target.law

    def on_cell(self, slot: int) -> nodes.AbstractExpression:
        mesh = self.space.domain
        if not isinstance(mesh, nodes.ParametrisedDomain):
            raise TypeError("Choose a parametrised domain for the interpolation target")

        physical_cell = mesh[slot]
        space = self._basix_reference_space[slot]
        source = self.expression

        ambient = ambient_domain(mesh)
        if source.domain == ambient:
            ambient_map = domain_map(physical_cell.source, cell_coordinates(physical_cell), ambient)
            source = pull_back(source, ambient_map)
        else:
            source = pull_back(source, physical_cell)

        return _interpolate_cell(source, space, jacobian(physical_cell), self._target.law)


def interpolate(f: nodes.AbstractExpression, V: nodes.AbstractSpace) -> Interpolate:
    """Interpolate into a named space or a mapped Basix space.

    A shared DOF takes its last value entry in row-major order.
    """
    return Interpolate(f, V)


def _interpolate_cell(f, V: BasixSpace, J, law: types.TransformationLaw):
    """Apply the reference dual basis to the pulled-back components."""
    f = transform_components(f, law, J, inverse_map=True)
    basis = BasixBasis(V, 0)
    E = basis.element
    a = index(("interpolate", f, basis, "dof"))

    def axes(role, shape):
        return tuple(index(("interpolate", f, basis, role, k)) for k in range(len(shape)))

    blocks = axes("block", () if E.value_shape else f.value_shape)
    components = axes("components", E.value_shape)
    reference = axes("reference", E.value_shape)

    # Basix columns run over points within each value component.
    weights = E.interpolation_matrix.reshape(E.dim, *E.value_shape, len(E.points))
    q = index(("interpolate", f, basis, "point"))
    weights_at_q = table(np.moveaxis(weights, -1, 0))[q]

    pairing = index_sum(weights_at_q[(a, *components)] * f[(*blocks, *components)], *components)

    samples = pairing if pairing.domain is None else evaluate_at_points(pairing, E.points, q)
    dofs = index_sum(samples, q)

    return component_tensor(index_sum(dofs * basis[(a, *reference)], a), *blocks, *reference)
