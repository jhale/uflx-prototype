# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Oriented subentity inclusions, traces and facet geometry from Basix."""

from operator import index

import basix
import numpy as np

from uflx import domains, forms, geometry, nodes, spaces
from uflx.calculus import coordinate
from uflx.geometry import Coordinates
from uflx_extensions.literals import table
from uflx_extensions.reference_geometry import conormal_density

from ._entities import entity_vertices, selection
from ._sampling import facet_trace as facet_trace
from ._sampling import facet_values as facet_values
from ._sampling import sample_facet as sample_facet
from .cells import BasixCell


def subentity_inclusion(
    K: BasixCell,
    *,
    dimension: int,
    local_entity: int | nodes.AbstractExpression,
    permutation: int | nodes.AbstractExpression = 0,
) -> Coordinates:
    """Map the oriented reference subentity into K.

    The parameter domain is the reference cell of the selected entity in
    Basix local numbering. Dimension 0 selects a vertex and dimension 1
    selects an edge. Permutation 0 uses the canonical vertex order. Use
    an integer array entry such as ``facets[0]`` for a runtime selector. A runtime
    entity selector requires all entities of the chosen dimension to have the same type.
    """
    entity, row = selection(local_entity)
    order, permutation = selection(permutation)
    F, points = entity_vertices(K, dimension, entity, order)

    # The first vertex is the origin; the next dimension vertices span the facet.
    origins = points[:, :, 0]
    coordinates = table(origins)[row, permutation]

    for d in range(dimension):
        tangents = points[:, :, d + 1] - origins
        coordinates = coordinates + table(tangents)[row, permutation] * coordinate(F)[d]

    return Coordinates(F, coordinates, K)


# A facet also carries its outward reference area vector.
_Selection = tuple[nodes.Inclusion, Coordinates, nodes.AbstractExpression | None]


def subentity(
    cell: BasixCell | nodes.Domain | nodes.Inclusion,
    *,
    dimension: int,
    local_entity: int | nodes.AbstractExpression,
    permutation: int | nodes.AbstractExpression = 0,
) -> _Selection:
    """Return the parent cell, reference inclusion and outward reference area vector.

    The vector includes the reference facet's measure scaling. The third
    entry is None for subentities of higher codimension. For a multi-cell
    mesh, select a cell first. Use geometry.induced_domain(cell, inclusion)
    for integration, nested selections and intrinsic fields.
    """
    if not isinstance(cell, nodes.Inclusion):
        if len(geometry.reference_topology(cell).cell_types) != 1:
            raise ValueError("select a parent cell before taking a subentity")

        cell = cell[0]

    K = cell.source
    if not isinstance(K, BasixCell):
        raise TypeError("subentity requires a Basix reference cell")

    inclusion = subentity_inclusion(
        K, dimension=dimension, local_entity=local_entity, permutation=permutation
    )
    area = reference_facet_area_vector(K, local_entity) if dimension == K.dimension - 1 else None

    return cell, inclusion, area


def interface_coordinates(sides: tuple[_Selection, ...]) -> nodes.AbstractExpression:
    """Use the first side to parametrise the shared interface."""
    if sides == ():
        raise ValueError("Expected at least one side")

    for side in sides:
        if not isinstance(side, tuple) or len(side) != 3:
            raise TypeError("Expected an oriented cell selection")

    cell, inclusion, _ = sides[0]
    common = geometry.induced_coordinates(cell, inclusion)
    for parent, inclusion, _ in sides[1:]:
        if (
            inclusion.source != common.domain
            or not isinstance(parent.target, nodes.Domain)
            or parent.target.ambient.value_shape != common.value_shape
        ):
            raise ValueError("Interface sides must share reference and ambient domains")

    return common


def interface_domain(sides: tuple[_Selection, ...]) -> nodes.Domain:
    """Use the common interface coordinates to define a physical domain."""
    return domains.parametrised_domain(interface_coordinates(sides))


def interface_values(
    expression: nodes.AbstractExpression | tuple[nodes.AbstractExpression, ...],
    sides: tuple[_Selection, ...],
) -> tuple[nodes.PullBack, ...]:
    """Restrict a common expression or one expression per incident cell."""
    common = interface_domain(sides)
    fields = expression if isinstance(expression, tuple) else (expression,) * len(sides)
    return tuple(
        geometry.restrict(field, cell, inclusion, domain=common)
        for field, (cell, inclusion, _) in zip(fields, sides, strict=True)
    )


def interface_normals(sides: tuple[_Selection, ...]) -> tuple[nodes.PullBack, ...]:
    """Return each side's outward unit conormal on the common domain."""
    common = interface_domain(sides)
    return tuple(
        geometry.conormal(cell, inclusion, area, domain=common) for cell, inclusion, area in sides
    )


def measure_substitution(
    sides: tuple[_Selection, ...],
) -> dict[nodes.AbstractExpression, nodes.AbstractExpression]:
    """Reuse the first conormal's length in the interface measure.

    Apply after passes.expand_integrals when the form already uses the
    first normal. The surface Jacobian equals the parent measure density
    times the length of the transformed reference area vector.
    """
    x = interface_coordinates(sides)
    cell, inclusion, area = sides[0]
    if area is None:
        raise ValueError("The interface measure requires a physical facet")

    _, scale = conormal_density(geometry.cell_coordinates(cell), area)
    return {geometry.density(x): geometry.pull_back(scale, inclusion)}


def trace_substitutions(
    facet: nodes.Domain, sides: tuple[_Selection, ...]
) -> dict[nodes.Base, nodes.Base]:
    """Realise a named facet and its trace operators on oriented cells.

    Use the mapping with binding.replace alongside the finite element spaces.
    Repeated parents select successive cells of one coordinate field.
    With explicit cell maps the facet stays abstract. Supply its coordinates
    to change_variables and use conormal on each side for physical normals.
    """
    if len(sides) != len(facet.parents):
        raise ValueError("Expected one oriented cell per facet side")

    operators = geometry.trace_operators(facet)
    substitutions: dict[nodes.Base, nodes.Base] = {}
    placements = {}
    fields = []
    for i, (parent, (cell, _, _)) in enumerate(zip(facet.parents, sides, strict=True)):
        mesh = cell.target
        if not isinstance(mesh, nodes.Domain) or mesh.unparametrised != parent:
            raise ValueError("Facet side belongs to another parent domain")

        placement = (mesh, cell.coordinates)
        if placements.setdefault(parent, placement) != placement:
            raise ValueError("Use one parametrisation for each parent domain")

        if mesh != parent:
            substitutions[parent] = mesh

        if cell.slot != facet.parents[:i].count(parent):
            raise ValueError("Select each parent's cells in trace order")

        fields.append(
            forms.variable("g", spaces.function_space("scalar", mesh, spaces.euclidean_space()))
        )

    common = interface_domain(sides) if substitutions else facet
    if common != facet:
        substitutions[facet] = common

    for op, g, (cell, inclusion, _) in zip(operators, fields, sides, strict=True):
        trace = geometry.restrict(g, cell, inclusion, domain=common)
        substitutions[op] = forms.operator(trace, g)

    return substitutions


def reference_facet_normal(
    K: BasixCell, local_facet: int | nodes.AbstractExpression
) -> nodes.AbstractExpression:
    """Return the outward unit normal to a facet of K in Basix local numbering."""
    if K.dimension == 0:
        raise ValueError("a point has no facets")

    return _facet_vector(basix.cell.facet_outward_normals(K.cell_type), local_facet)


def reference_facet_area_vector(
    K: BasixCell, local_facet: int | nodes.AbstractExpression
) -> nodes.AbstractExpression:
    """Outward normal scaled by the density of the reference facet map."""
    if K.dimension <= 1:
        return reference_facet_normal(K, local_facet)

    tangents = basix.cell.facet_jacobians(K.cell_type)
    metric = tangents.transpose(0, 2, 1) @ tangents
    density = np.sqrt(np.linalg.det(metric))
    normals = basix.cell.facet_outward_normals(K.cell_type)
    return _facet_vector(normals * density[:, None], local_facet)


def _facet_vector(vectors, local_facet):
    if isinstance(local_facet, nodes.AbstractExpression):
        return table(vectors)[local_facet]

    facet = index(local_facet)
    if not 0 <= facet < len(vectors):
        raise IndexError("local facet number is outside the reference cell")

    return table(vectors[facet])
