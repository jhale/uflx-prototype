# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Interpolation as a linear operator from a source space to a finite element field."""

import numpy as np
from basix.finite_element import FiniteElement

from uflx import forms, geometry, nodes, spaces, types
from uflx.tensors import component_tensor, index, index_sum
from uflx_extensions.literals import table
from uflx_extensions.quadrature import evaluate_at_points

from . import spaces as basix_spaces


def operator(
    source: nodes.AbstractSpace, target: nodes.AbstractSpace, cell: nodes.Inclusion
) -> nodes.Operator:
    """Construct the interpolation operator from source to target on a physical cell.

    Apply it with ``forms.apply(I, f)``. For a disjoint union, select the target
    with ``basix_spaces.cell_space(V, slot)`` first. The operator evaluates the interpolation
    functionals, independently of the quadrature used to integrate the resulting
    field. The source may also be a field on the ambient coordinate space.
    """
    mapping = spaces.transport(target)
    if mapping is None or not isinstance(target.domain, nodes.Domain):
        raise TypeError("expected a mapped Basix interpolation target on a physical cell")

    reference_space, law = mapping
    domain = target.domain
    f, data = _coefficients(source, reference_space, domain, target.value_shape, law, cell)
    return forms.operator(forms.apply(basix_spaces.basis(target), data), f)


def _on_cell(
    symbol: nodes.Variable, target: nodes.AbstractSpace, cell: nodes.Inclusion
) -> nodes.Operator:
    """Interpolate reference components and return physical components on the cell."""
    if not isinstance(symbol.domain, nodes.Domain) or symbol.domain != cell.target:
        raise ValueError("Interpolation requires a matching cell")

    (source,) = symbol.argument_spaces
    if not isinstance(source, nodes.AbstractSpace):
        raise ValueError("Expected a single interpolation source")

    law = basix_spaces._reference_law(target)
    if geometry.mapped_shape(law, target.value_shape, symbol.domain) != symbol.value_shape:
        raise ValueError("Interpolation target has incompatible physical shape")

    f, data = _coefficients(source, target, symbol.domain, symbol.value_shape, law, cell)
    local = forms.apply(basix_spaces.basis(target), data)
    return forms.operator(geometry.transform_components(local, law, geometry.jacobian(cell)), f)


def _coefficients(
    source: nodes.AbstractSpace,
    reference_space: nodes.AbstractSpace,
    domain: nodes.Domain,
    shape: tuple[types.Extent, ...],
    law: types.TransformationLaw,
    cell: nodes.Inclusion,
) -> tuple[nodes.Variable, nodes.AbstractExpression]:
    ambient = geometry.ambient_domain(domain)
    if source.domain not in (None, domain, ambient):
        raise ValueError("input domain must match the target or its ambient domain")

    if source.argument_spaces:
        raise ValueError("expected a field without argument slots")

    if source.value_shape != shape:
        raise ValueError("input and physical target value shapes must match")

    if source.scalar_type != reference_space.scalar_type:
        raise ValueError("input and target scalar types must match")

    reference, _ = basix_spaces.element_and_value(reference_space)
    if reference is None:
        raise ValueError("expected one Basix element per cell of the interpolation target")

    if isinstance(reference.domain, nodes.DisjointUnion):
        raise ValueError("Select a cell before constructing the interpolation operator")

    if cell.target != domain or cell.source != reference.domain:
        raise ValueError("cell must match the target domain and reference element")

    (element,) = basix_spaces.elements(reference)
    if element.interpolation_nderivs:
        raise NotImplementedError("interpolation with derivative DOFs is not supported")

    f = forms.variable("f", source)
    if source.domain == ambient:
        values = geometry.pull_back(f, geometry.cell_coordinates(cell), source=cell.source)
    else:
        values = geometry.pull_back(f, cell)

    local = geometry.transform_components(values, law, geometry.jacobian(cell), inverse_map=True)
    return f, _dofs(local, element)


def _dofs(
    field: nodes.AbstractExpression, element: FiniteElement[np.float32] | FiniteElement[np.float64]
) -> nodes.AbstractExpression:
    """Apply the dual basis to the reference components, keeping any block axes."""
    i, q = index("dof"), index("point")
    rank = len(element.value_shape)
    components = tuple(index(("component", j)) for j in range(rank))
    blocks = tuple(index(("block", j)) for j in range(len(field.value_shape) - rank))

    # Basix numbers the points within each value component.
    weights = element.interpolation_matrix.reshape(
        element.dim, *element.value_shape, len(element.points)
    )
    matrix = table(np.moveaxis(weights, -1, 0))
    pairing = index_sum(matrix[q, i, *components] * field[(*blocks, *components)], *components)
    samples = evaluate_at_points(pairing, element.points, q)

    return component_tensor(index_sum(samples, q), i, *blocks)
