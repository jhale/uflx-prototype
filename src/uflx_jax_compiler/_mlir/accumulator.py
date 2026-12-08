"""Lower UFCx accumulation to destination-style Linalg operations."""

from jaxlib.mlir import ir
from jaxlib.mlir.dialects import arith, func


def is_zero_fill(value):
    """Whether a Linalg destination was filled with a scalar constant zero."""
    if isinstance(value, ir.BlockArgument) or value.owner.name != "linalg.fill":
        return False
    seed = value.owner.operands[0]
    return (
        not isinstance(seed, ir.BlockArgument)
        and seed.owner.name == "arith.constant"
        and seed.owner.attributes["value"].value == 0
    )


def _zero_seeded_sum(value):
    """Find a destination-style reduction that can start from the caller's tensor."""
    if isinstance(value, ir.BlockArgument) or len(list(value.uses)) != 1:
        return None
    op = value.owner
    if op.name != "linalg.generic" or len(op.operands) != 2 or len(op.results) != 1:
        return None
    if (
        ir.Attribute.parse("#linalg.iterator_type<reduction>")
        not in op.attributes["iterator_types"]
    ):
        return None
    if not is_zero_fill(op.operands[1]):
        return None
    block = op.regions[0].blocks[0]
    ops = list(block.operations)
    if (
        len(ops) == 2
        and ops[0].operation.name == "arith.addf"
        and set(ops[0].operands) == set(block.arguments)
        and ops[1].operands[0] == ops[0].result
    ):
        return op
    return None


def accumulate_result(entry):
    """Use A as the destination of the legalized sum or add the completed result."""
    block = entry.entry_block
    ret = list(block.operations)[-1]
    if ret.operation.name != "func.return" or len(ret.operands) != 1:
        raise ValueError("accumulation requires a single cell tensor")
    (value,) = ret.operands
    ty = value.type
    if not ty.has_static_shape or str(ty.element_type) not in {"f32", "f64"}:
        raise ValueError("accumulation requires a statically shaped float32 or float64 tensor")
    reduction = _zero_seeded_sum(value)
    dest = block.add_argument(ir.MemRefType.get(ty.shape, ty.element_type), entry.location)
    entry.function_type = ir.TypeAttr.get(
        ir.FunctionType.get([a.type for a in block.arguments], [])
    )
    entry.arg_attrs = ir.ArrayAttr.get([*entry.arg_attrs, ir.DictAttr.get({})])
    if "res_attrs" in entry.attributes:
        del entry.attributes["res_attrs"]

    with ir.InsertionPoint(reduction if reduction is not None else ret):
        initial = ir.Operation.create(
            "bufferization.to_tensor",
            operands=[dest],
            results=[ty],
            attributes={"restrict": ir.UnitAttr.get(), "writable": ir.UnitAttr.get()},
        ).result

    with ir.InsertionPoint(ret):
        if reduction is None:
            result = arith.addf(initial, value)
        else:
            reduction.operands[1] = initial
            result = value

        ir.Operation.create(
            "bufferization.materialize_in_destination",
            operands=[result, dest],
            attributes={"writable": ir.UnitAttr.get()},
        )
        func.ReturnOp([])
    ret.operation.erase()
