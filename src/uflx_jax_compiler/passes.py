# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Symbolic preparation shared by compiler targets before quadrature and tracing."""

import numpy as np

from uflx import nodes
from uflx._src.algorithms.traversal import preorder, resolve
from uflx._src.tensors import expand_small_determinant
from uflx.algorithms import (
    argument_leaves,
    bottom_up,
    expression_operands,
    map_values,
    occurs_in_values,
)
from uflx.calculus import integral
from uflx.geometry import jacobian
from uflx.nodes import (
    AbstractExpression,
    CellMap,
    Determinant,
    DirectionalDerivative,
    Mesh,
    PullBack,
)
from uflx_extensions.quadrature import keeps_quadrature_point
from uflx_extensions.runtime_arrays import runtime_array


def lower(f: AbstractExpression) -> AbstractExpression:
    """Lower a compiler input with small determinant derivatives."""
    from uflx.passes import expand_applications
    from uflx.passes import lower as core_lower

    expanded = expand_applications(f)
    meshes = set()
    for node in preorder(expanded):
        if isinstance(node.domain, Mesh):
            meshes.add(node.domain)
        if (
            isinstance(node, PullBack)
            and isinstance(node.map, CellMap)
            and isinstance(node.map.parent, Mesh)
        ):
            meshes.add(node.map.parent)
    jacobians = {jacobian(cell) for mesh in meshes for cell in mesh}
    jacobians = {
        J for J in jacobians if not J.free_indices and 0 < J.value_shape[1] <= J.value_shape[0]
    }

    def prepare(node: AbstractExpression) -> AbstractExpression:
        if not isinstance(node, DirectionalDerivative):
            return node
        variables = argument_leaves(node.variable)

        def expand(det: AbstractExpression) -> AbstractExpression:
            if not isinstance(det, Determinant) or det.matrix.value_shape not in ((2, 2), (3, 3)):
                return det
            matrix = det.matrix
            if matrix in jacobians or not any(
                occurs_in_values(variable, matrix) for variable in variables
            ):
                return det

            return expand_small_determinant(matrix)

        return map_values(node, lambda body: bottom_up(body, expand), ("expression",))

    return core_lower(bottom_up(expanded, prepare))


def extract_geometry(reference_integral, cell_map, *, dtype=np.float64):
    """Return a reference integral and a mapping from pointwise operands to geometry expressions.

    Extract maximal real expressions built from the cell parameterisation,
    reference coordinates and literals, with no free indices. Each operand has
    the given dtype and the shape of its value at one reference point. The same geometry expression
    yields the same operand across integrals and quadrature rules.
    Leave mixed spatial derivatives and operations that resample fields intact.
    """
    if not isinstance(reference_integral, nodes.Integral):
        raise TypeError("expected a single reference-cell Integral")
    cell = cell_map.reference_cell
    if reference_integral.integration_domain != cell:
        raise ValueError("the integral must be on the geometry map's reference cell")
    integrand = reference_integral.expression
    chart = cell_map.parameterisation

    # False means fixed, True means coordinate-dependent, None needs other data.
    dependencies = {}

    def classify(node):
        depends = None
        if node is chart:
            depends = True
        elif isinstance(
            node, (nodes.Integer, nodes.Float, nodes.Complex, nodes.Boolean, nodes.Zero)
        ):
            depends = False
        elif isinstance(node, nodes.Coordinate) and node.domain == cell:
            depends = False
        elif keeps_quadrature_point(node) and not isinstance(node, nodes.PullBack):
            children = [dependencies[child] for child in expression_operands(node)]
            if None not in children and node.domain in (None, cell):
                depends = any(children)
        if isinstance(node, nodes.Indexed) and any(
            isinstance(i, nodes.AbstractExpression) for i in node.indices
        ):
            depends = None
        if node.argument_spaces or any(
            isinstance(n, nodes.AbstractExtent)
            for n in (*node.value_shape, *(n for _, n in node.free_indices))
        ):
            depends = None
        dependencies[node] = depends
        return node

    bottom_up(integrand, classify)
    geometry = {}
    rewritten = {}

    def split(node):
        if dependencies[node] and not node.free_indices and node.scalar_type == "real":
            operand = runtime_array(f"geometry_{node.digest:032x}", node.value_shape, dtype=dtype)
            geometry[operand] = node
            return operand
        # A point value cannot supply a spatial derivative or a value at a different point.
        # A form can also bind the geometry field used in its body.
        if not keeps_quadrature_point(node) or isinstance(
            node,
            (
                nodes.Form,
                nodes.Gradient,
                nodes.Divergence,
                nodes.Curl,
                nodes.PullBack,
                nodes.Conditional,
            ),
        ):
            return node
        yield from expression_operands(node)
        return map_values(node, rewritten.__getitem__)

    residual = resolve(integrand, split, rewritten)
    return integral(residual, cell), geometry
