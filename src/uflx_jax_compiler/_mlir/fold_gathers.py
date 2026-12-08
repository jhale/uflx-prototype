"""Fold constant table gathers before StableHLO loses their indexing semantics."""

from math import prod

from jaxlib.mlir import ir
from jaxlib.mlir.dialects import func, stablehlo

# Only table layout and integer index construction are evaluated here.
_LAYOUT = {
    "stablehlo.constant",
    "stablehlo.broadcast_in_dim",
    "stablehlo.concatenate",
    "stablehlo.reshape",
    "stablehlo.slice",
    "stablehlo.transpose",
    "stablehlo.gather",
}
_INDEX = {
    "stablehlo.add",
    "stablehlo.compare",
    "stablehlo.convert",
    "stablehlo.iota",
    "stablehlo.select",
    "stablehlo.subtract",
}


def _constant_slice(gather):
    """Collect a bounded, closed SSA graph in operand-first order."""
    ordered = {}
    pending = [(gather.result, False)]
    elements = 0
    while pending:
        value, visited = pending.pop()
        if value in ordered:
            continue
        if visited:
            ordered[value] = value.owner
            continue
        if isinstance(value, ir.BlockArgument):
            return None
        op = value.owner
        ty = ir.RankedTensorType(value.type)
        if not ty.has_static_shape or str(ty.element_type) not in {
            "i1",
            "i32",
            "i64",
            "f32",
            "f64",
        }:
            return None
        if op.name not in _LAYOUT and not (
            op.name in _INDEX
            and all(isinstance(v.type.element_type, ir.IntegerType) for v in (*op.operands, value))
        ):
            return None
        # Bound interpreter work, including intermediate broadcasts of splats.
        elements += prod(ty.shape)
        if elements > 65536:
            return None
        pending.append((value, True))
        pending.extend((operand, False) for operand in op.operands)
    return ordered


def fold_constant_gathers(module):
    gathers = []

    def collect(op):
        if op.name == "stablehlo.gather":
            gathers.append(op)
        return ir.WalkResult.ADVANCE

    module.operation.walk(collect)
    for gather in gathers:
        graph = _constant_slice(gather)
        if graph is None:
            continue
        program = ir.Module.create()
        with ir.InsertionPoint(program.body):
            entry = func.FuncOp("main", ([], [gather.result.type]))
        with ir.InsertionPoint(entry.add_entry_block()):
            copies = {}
            for value, op in graph.items():
                copy = op.clone()
                for i, operand in enumerate(op.operands):
                    copy.operands[i] = copies[operand]
                copies[value] = copy.result
            func.ReturnOp([copies[gather.result]])
        (table,) = stablehlo.eval_module(program, [])
        with ir.InsertionPoint(gather):
            gather.result.replace_all_uses_with(stablehlo.constant(table))
        gather.erase()
