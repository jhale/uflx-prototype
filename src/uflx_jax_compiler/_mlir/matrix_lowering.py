"""Import the UFLx matrix composites and lower operations on the same SSA matrix."""

from jaxlib.mlir import ir
from jaxlib.mlir.dialects import func
from jaxlib.mlir.dialects import stablehlo as hlo

from .simplex import edge_jacobian, map_vertex_gradients


def import_matrix_ops(module):
    composites = []

    def collect(op):
        if op.name == "stablehlo.composite":
            attrs = op.attributes
            if (
                attrs["name"].value in {"uflx.det", "uflx.inverse"}
                and ("version" not in attrs or attrs["version"].value == 0)
                and ("composite_attributes" not in attrs or not len(attrs["composite_attributes"]))
            ):
                composites.append(op)
        return ir.WalkResult.ADVANCE

    module.operation.walk(collect)
    # The jaxlib context does not expose dynamic IRDL registration. These two
    # operations are lowered before leaving this context.
    operations = []
    if composites:
        module.context.allow_unregistered_dialects = True
    for composite in composites:
        with ir.InsertionPoint(composite):
            op = ir.Operation.create(
                composite.attributes["name"].value,
                results=[composite.result.type],
                operands=composite.operands,
                attributes={"decomposition": composite.attributes["decomposition"]},
            )
        composite.result.replace_all_uses_with(op.result)
        composite.erase()
        operations.append(op)
    return operations


def _minor(a, b, c, d):
    return hlo.subtract(hlo.multiply(a, d), hlo.multiply(b, c))


def _small_matrix_results(matrix, with_inverse):
    ty = matrix.type
    batch = ty.shape[:-2]
    rank = len(batch)

    def entry(i, j):
        return hlo.slice(matrix, [0] * rank + [i, j], [*batch, i + 1, j + 1], [1] * (rank + 2))

    results = {}
    if ty.shape[-1] == 2:
        a, b, c, d = (entry(i, j) for i in range(2) for j in range(2))
        det = _minor(a, b, c, d)
        if with_inverse:
            rows = ((d, hlo.negate(b)), (hlo.negate(c), a))
    else:
        a, b, c, d, e, f, g, h, i = (entry(row, col) for row in range(3) for col in range(3))
        c00, c01, c02 = _minor(e, f, h, i), _minor(f, d, i, g), _minor(d, e, g, h)
        det = hlo.add(hlo.add(hlo.multiply(a, c00), hlo.multiply(b, c01)), hlo.multiply(c, c02))
        if with_inverse:
            # The adjugate is the transpose of the cofactor matrix.
            rows = (
                (c00, _minor(c, b, i, h), _minor(b, c, e, f)),
                (c01, _minor(a, c, g, i), _minor(c, a, f, d)),
                (c02, _minor(b, a, h, g), _minor(a, b, d, e)),
            )

    if with_inverse:
        one = hlo.constant(
            ir.DenseElementsAttr.get_splat(det.type, ir.FloatAttr.get(ty.element_type, 1))
        )
        reciprocal = hlo.divide(one, det)
        adjugate = hlo.concatenate([hlo.concatenate(list(row), rank + 1) for row in rows], rank)
        scale = hlo.broadcast_in_dim(ty, reciprocal, list(range(rank + 2)))
        results["uflx.inverse"] = hlo.multiply(adjugate, scale)

    results["uflx.det"] = hlo.reshape(ir.RankedTensorType.get(batch, ty.element_type), det)
    return results


def lower_matrix_ops(operations):
    groups = {}
    for op in operations:
        groups.setdefault((op.block, op.operands[0]), []).append(op)
    for ops in groups.values():
        matrix = ops[0].operands[0]
        ty = matrix.type
        names = {op.name for op in ops}
        results = {}
        if (
            "uflx.det" in names
            and all(len(op.operands) == 1 for op in ops)
            and ty.has_static_shape
            and ty.shape[-2:] in ([2, 2], [3, 3])
            and str(ty.element_type) in {"f32", "f64"}
        ):
            with ir.InsertionPoint(ops[0]):
                jacobian = edge_jacobian(matrix)
                results = _small_matrix_results(
                    jacobian if jacobian is not None else matrix,
                    "uflx.inverse" in names and (ty.shape[-1] == 2 or jacobian is not None),
                )
        for op in ops:
            replacement = results.get(op.name)
            if replacement is None:
                with ir.InsertionPoint(op):
                    replacement = func.CallOp(
                        [op.result.type], op.attributes["decomposition"], list(op.operands)
                    ).result
            op.result.replace_all_uses_with(replacement)
            if op.name == "uflx.inverse":
                map_vertex_gradients(replacement)
            op.erase()
