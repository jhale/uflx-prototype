# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

"""Symbolic Basix basis functions and derivative table indexing."""

from collections.abc import Iterator
from functools import reduce
from itertools import product
from operator import add, mul
from typing import Literal, cast, final

import basix
import numpy as np
from basix.finite_element import FiniteElement
from typing_extensions import override

from uflx import calculus, extension, geometry, nodes, tensors, types
from uflx.arithmetic import zero
from uflx.forms import function, value_space
from uflx_extensions import literals, quadrature

from ._layout import split_value
from .cells import BasixCell
from .spaces import BasixSpace, _check_hermite_triangle


@final
class BasixBasis(extension.AbstractExpression):
    """The native basis of one cell, extended by zero on other cell slots."""

    identifier = "uflx_basix.BasixBasis"
    is_pointwise = False

    space: BasixSpace
    cell_slot: int

    scalar_type = cast('Literal["real"]', "real")

    @override
    def _validate(self) -> None:
        if type(self.cell_slot) is not int:
            raise TypeError("cell slot must be an integer")

        if not 0 <= self.cell_slot < len(self.space.element_data):
            raise ValueError("basis slot is outside the space")

    @property
    def domain(self) -> types.FieldDomain:
        return self.space.domain

    @property
    def element(self) -> FiniteElement[np.float32] | FiniteElement[np.float64]:
        return self.space.element_data[self.cell_slot].native

    @property
    def value_shape(self) -> tuple[int, ...]:
        return (self.element.dim, *self.element.value_shape)

    def expand_pullback(
        self, mapping: nodes.DomainMap | nodes.Inclusion
    ) -> nodes.AbstractExpression | None:
        """Restrict the zero extension to the selected cell."""
        if not isinstance(mapping, nodes.Inclusion) or mapping.target != self.domain:
            return None

        if mapping.slot != self.cell_slot:
            return zero(self.value_shape, (), (), self.scalar_type)

        return BasixBasis(self.space[self.cell_slot], 0)


def _projected_bases(
    factors: tuple[BasixSpace, ...], domain: types.SpatialDomain
) -> tuple[nodes.PullBack, ...]:
    """Pull each basis back along its coordinate projection, in DOF axis order."""
    x = calculus.coordinate(domain)
    columns = []
    start = 0

    for factor in factors:
        if not isinstance(factor.domain, BasixCell):
            raise ValueError("Expected reference cell factors")

        stop = start + factor.domain.dimension
        coordinates = tensors.tensor(tuple(x[k] for k in range(start, stop)))
        projection = geometry.domain_map(domain, coordinates, factor.domain)
        columns.append(geometry.pull_back(BasixBasis(factor, 0), projection))
        start = stop

    return tuple(columns)


def _cell_expansion(
    space: nodes.AbstractSpace, factorise: bool
) -> tuple[nodes.AbstractExpression, nodes.Function]:
    """Contract local coefficients with the basis on one reference cell."""
    factors, _ = _space_factors(space, factorise)
    d = function(_dof_space(space, factorise), ("basis", space))
    domain = space.domain

    if len(factors) > 1:
        reference = domain.source if isinstance(domain, nodes.ParametrisedDomain) else domain
        columns = _projected_bases(factors, reference)
        axes = tuple(tensors.index(("dof", k)) for k in range(len(columns)))
        phi = reduce(mul, (c[i] for c, i in zip(columns, axes, strict=True)))
        return tensors.index_sum(d[axes] * phi, *axes), d

    B = BasixBasis(factors[0], 0)
    coefficients: nodes.AbstractExpression = d
    if isinstance(domain, nodes.ParametrisedDomain) and B.element.interpolation_nderivs > 0:
        _check_hermite_triangle(factors[0], domain)
        coefficients = _hermite_coefficients(B.element, domain, d)

    i = tensors.index("dof")
    return tensors.index_sum(coefficients[i] * B[i], i), d


def _packed_expansion(
    base: BasixSpace, cells: tuple[nodes.AbstractSpace, ...], factorise: bool
) -> tuple[nodes.AbstractExpression, tuple[nodes.Function, ...]]:
    """Sum the cell expansions, each extended by zero off its own cell."""
    i = tensors.index("dof")
    arrays = []
    terms = []

    for slot, local in enumerate(cells):
        if factorise and base.element_data[slot].tensor_factors:
            raise NotImplementedError("Cannot factorise a packed basis")

        d = function(_dof_space(local, False), ("basis", base, slot))
        arrays.append(d)
        terms.append(tensors.index_sum(d[i] * BasixBasis(base, slot)[i], i))

    return reduce(add, terms), tuple(arrays)


def _hermite_coefficients(
    element: FiniteElement[np.float32] | FiniteElement[np.float64],
    domain: nodes.ParametrisedDomain,
    data: nodes.Function,
) -> nodes.AbstractExpression:
    """Convert physical vertex gradients to reference gradients by the chain rule."""
    # Basix orders samples at each point as (value, dx, dy). Only vertices
    # carry derivatives. The value at the mapped barycentre stays unchanged.
    weights = element.interpolation_matrix.reshape(element.dim, len(element.points), 3)
    gradients = weights[:, :, 1:].transpose(1, 2, 0)
    vertices = np.flatnonzero(np.any(gradients, axis=(1, 2)))

    components = tuple(tensors.index(("component", k)) for k in range(1, len(data.value_shape)))
    d = data[..., *components]

    # R selects one vertex gradient. Its transpose restores the same DOF slots.
    i = tensors.index("vertex")
    R = literals.array(gradients[vertices])[i]
    J = quadrature.evaluate_at_points(geometry.jacobian(domain), element.points[vertices], i)
    gradient = tensors.transpose(J) @ (R @ d)
    derivatives = tensors.index_sum(tensors.transpose(R) @ gradient, i)

    j = tensors.index("dof")
    mask = literals.array(np.any(weights[:, :, 0], axis=1))
    values = tensors.component_tensor(mask[j] * d[j], j)
    return tensors.component_tensor(values + derivatives, *components)


def derivative_rows(dimension: int, order: int) -> tuple[int, ...]:
    """Return Basix row indices in the order of a dense derivative tensor."""
    return tuple(
        basix.index(*(axes.count(d) for d in range(dimension)))
        for axes in product(range(dimension), repeat=order)
    )


def _fixed(n: types.Extent) -> int:
    if not isinstance(n, int):
        raise ValueError("Expected fixed finite element dimensions")

    return n


def _factors(
    field: nodes.Function, factorise: bool
) -> tuple[tuple[BasixSpace, ...], tuple[int, ...]]:
    """Reference basis in the field's own DOF order."""
    if isinstance(field.domain, nodes.Domain):
        raise ValueError(
            "Choose a parametrised domain before discretising fields on a named domain"
        )

    factors, shape = _space_factors(field.space, factorise)
    if isinstance(field.domain, nodes.ParametrisedDomain) and any(
        factor.elements[0].interpolation_nderivs > 0 for factor in factors
    ):
        raise NotImplementedError(
            "Expand physical derivative DOFs with spaces.basis before lowering"
        )

    return factors, shape


def _dof_space(space: nodes.AbstractSpace, factorise: bool) -> nodes.ValueSpace:
    """Derive the coefficient array space directly from the basis."""
    if isinstance(space, nodes.ValueSpace):
        return space

    factors, shape = _space_factors(space, factorise)
    return value_space((*(f.elements[0].dim for f in factors), *shape))


def _space_factors(
    space: nodes.AbstractSpace, factorise: bool
) -> tuple[tuple[BasixSpace, ...], tuple[int, ...]]:
    if space.scalar_type != "real":
        raise ValueError("Expected a real field")

    leaves, value = split_value(space)
    shape = () if value is None else tuple(map(_fixed, value.value_shape))

    if not bool(leaves) or not all(isinstance(s, BasixSpace) for s in leaves):
        raise ValueError("Expected Basix factors")

    factors = cast(tuple[BasixSpace, ...], leaves)
    if sum(bool(s.value_shape) for s in factors) + bool(shape) > 1:
        raise ValueError("Expected at most one non-scalar factor")

    if len(factors) > 1:
        return factors, shape

    (space,) = factors
    if len(space.element_data) != 1:
        raise ValueError("Expected a real Basix field on one cell type")

    if factorise and bool(elements := space.element_data[0].tensor_factors):
        cell = space[0].domain
        if not isinstance(cell, BasixCell):
            raise ValueError("Expected a Basix cell")

        factors = tuple(
            BasixSpace(c, (e,), space.scalar_type)
            for c, e in zip(cell.factors, elements, strict=True)
        )

        return factors, shape

    return (space,), shape


def _gradient_base(node: nodes.AbstractExpression) -> nodes.AbstractExpression:
    while isinstance(node, nodes.Gradient) and node.domain == node.expression.domain:
        node = node.expression

    return node


def _product_components(
    shape: tuple[int, ...], rank: int, dimensions: tuple[int, ...]
) -> Iterator[tuple[tuple[int, ...], tuple[tuple[int, ...], ...]]]:
    """Route each derivative direction to its local axis on one factor."""
    ranges = []
    start = 0

    for dim in dimensions:
        ranges.append(range(start, start + dim))
        start += dim

    for entry in product(*map(range, shape)):
        yield (
            entry[:rank],
            tuple(tuple(d - axes.start for d in entry[rank:] if d in axes) for axes in ranges),
        )
