"""Symbolic preparation shared by compiler targets before quadrature and tracing."""

from uflx._src.algorithms.traversal import preorder
from uflx._src.tensors import expand_small_determinant
from uflx.algorithms import argument_leaves, bottom_up, map_values, occurs_in_values
from uflx.geometry import jacobian
from uflx.nodes import (
    AbstractExpression,
    CellMap,
    Determinant,
    DirectionalDerivative,
    Mesh,
    PullBack,
)

from ._geometry_tables import extract_geometry as extract_geometry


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
