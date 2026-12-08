"""Import the UFLx matrix composites and lower operations on the same SSA matrix."""

from jaxlib.mlir import ir
from jaxlib.mlir.dialects import func
from jaxlib.mlir.dialects import stablehlo as hlo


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


def _inverse_and_det_2x2(matrix):
    ty = matrix.type
    batch = ty.shape[:-2]
    rank = len(batch)

    def entry(i, j):
        return hlo.slice(matrix, [0] * rank + [i, j], [*batch, i + 1, j + 1], [1] * (rank + 2))

    a, b, c, d = (entry(i, j) for i in range(2) for j in range(2))
    det = hlo.subtract(hlo.multiply(a, d), hlo.multiply(b, c))
    one = hlo.constant(
        ir.DenseElementsAttr.get_splat(det.type, ir.FloatAttr.get(ty.element_type, 1))
    )
    reciprocal = hlo.divide(one, det)
    top = hlo.concatenate([d, hlo.negate(b)], rank + 1)
    bottom = hlo.concatenate([hlo.negate(c), a], rank + 1)
    adjugate = hlo.concatenate([top, bottom], rank)
    scale = hlo.broadcast_in_dim(ty, reciprocal, list(range(rank + 2)))
    return {
        "uflx.inverse": hlo.multiply(adjugate, scale),
        "uflx.det": hlo.reshape(ir.RankedTensorType.get(batch, ty.element_type), det),
    }


def lower_matrix_ops(operations):
    groups = {}
    for op in operations:
        groups.setdefault((op.block, op.operands[0]), []).append(op)
    for ops in groups.values():
        matrix = ops[0].operands[0]
        ty = matrix.type
        paired = len({op.name for op in ops}) == 2
        if (
            paired
            and all(len(op.operands) == 1 for op in ops)
            and ty.has_static_shape
            and ty.shape[-2:] == [2, 2]
            and str(ty.element_type) in {"f32", "f64"}
        ):
            with ir.InsertionPoint(ops[0]):
                results = _inverse_and_det_2x2(matrix)
            for op in ops:
                op.result.replace_all_uses_with(results[op.name])
                op.erase()
        else:
            for op in ops:
                with ir.InsertionPoint(op):
                    call = func.CallOp(
                        [op.result.type], op.attributes["decomposition"], list(op.operands)
                    )
                op.result.replace_all_uses_with(call.result)
                op.erase()
