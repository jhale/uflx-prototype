"""Lower products with exact barycentric derivative tables on a reference simplex."""

import numpy as np
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import stablehlo as hlo

from .fold_gathers import constant_table


def _simplex_product(op, *, edges):
    """Lower D.T @ X to edge differences, or D @ K to barycentric gradients."""
    if op.name != "stablehlo.dot_general" or len(op.result.type.shape) != 2:
        return None
    lhs, rhs = op.operands
    if isinstance(lhs, ir.BlockArgument) or len(lhs.type.shape) != 2 or len(rhs.type.shape) != 2:
        return None
    dim = lhs.type.shape[0 if edges else 1]
    expected = (dim, dim + 1) if edges else (dim + 1, dim)
    if (
        dim not in (2, 3)
        or not rhs.type.has_static_shape
        or str(lhs.type.element_type) not in {"f32", "f64"}
        or tuple(lhs.type.shape) != expected
        or rhs.type.element_type != lhs.type.element_type
        or op.result.type.element_type != rhs.type.element_type
    ):
        return None
    matmul = hlo.DotDimensionNumbers.get([], [], [1], [0])
    if op.attributes["dot_dimension_numbers"] != matmul or "algorithm" in op.attributes:
        return None
    table = constant_table(lhs.owner)
    gradients = np.vstack((-np.ones(dim), np.eye(dim)))
    if table is None or not np.array_equal(np.asarray(table), gradients.T if edges else gradients):
        return None

    width = rhs.type.shape[1]

    def row(i):
        return hlo.slice(rhs, [i, 0], [i + 1, width], [1, 1])

    if edges:
        origin = row(0)
        return hlo.concatenate([hlo.subtract(row(i + 1), origin) for i in range(dim)], 0)
    total = row(0)
    for i in range(1, dim):
        total = hlo.add(total, row(i))
    return hlo.concatenate([hlo.negate(total), rhs], 0)


def edge_jacobian(matrix):
    if isinstance(matrix, ir.BlockArgument) or matrix.owner.name != "stablehlo.transpose":
        return None
    source = matrix.owner.operands[0]
    if isinstance(source, ir.BlockArgument) or list(matrix.owner.attributes["permutation"]) != [
        1,
        0,
    ]:
        return None
    edges = _simplex_product(source.owner, edges=True)
    return hlo.transpose(edges, [1, 0]) if edges is not None else None


def map_vertex_gradients(inverse):
    for use in list(inverse.uses):
        dot = use.owner
        if use.operand_number == 1 and dot.name == "stablehlo.dot_general":
            with ir.InsertionPoint(dot):
                mapped = _simplex_product(dot, edges=False)
            if mapped is not None:
                dot.result.replace_all_uses_with(mapped)
                dot.erase()
