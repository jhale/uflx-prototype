"""Lower UFCx accumulation to destination-style Linalg operations."""

from jaxlib.mlir import ir
from jaxlib.mlir.dialects import arith, func


def expose_sum_samples(entry):
    """Return the samples of a terminal StableHLO sum for destination-style lowering."""
    ret = list(entry.entry_block.operations)[-1]
    if ret.operation.name != "func.return" or len(ret.operands) != 1:
        raise ValueError("accumulation requires a single cell tensor")
    (value,) = ret.operands
    ty = value.type
    if not ty.has_static_shape or str(ty.element_type) not in {"f32", "f64"}:
        raise ValueError("accumulation requires a statically shaped float32 or float64 tensor")

    if isinstance(value, ir.BlockArgument) or value.owner.name != "stablehlo.reduce":
        return ty, None
    reduction = value.owner
    if len(reduction.operands) != 2 or len(list(value.uses)) != 1:
        return ty, None
    samples, seed = reduction.operands
    if isinstance(seed, ir.BlockArgument) or seed.owner.name != "stablehlo.constant":
        return ty, None
    if seed.owner.attributes["value"][0] != 0:
        return ty, None

    block = reduction.regions[0].blocks[0]
    ops = list(block.operations)
    if not (
        len(ops) == 2
        and ops[0].operation.name == "stablehlo.add"
        and set(ops[0].operands) == set(block.arguments)
        and ops[1].operands[0] == ops[0].result
    ):
        return ty, None

    # Legalize the sample calculation normally. Linalg takes a tensor seed,
    # whereas StableHLO requires a scalar seed even for a matrix result.
    dims = ir.DenseI64ArrayAttr.get(sorted(reduction.attributes["dimensions"]))
    ret.operands[0] = samples
    entry.function_type = ir.TypeAttr.get(
        ir.FunctionType.get([a.type for a in entry.arguments], [samples.type])
    )
    reduction.erase()
    return ty, dims


def accumulate_result(entry, ty, dims):
    """Use A as the destination of a sum reduction or an elementwise addition."""
    block = entry.entry_block
    ret = list(block.operations)[-1]
    (value,) = ret.operands
    dest = block.add_argument(ir.MemRefType.get(ty.shape, ty.element_type), entry.location)
    entry.function_type = ir.TypeAttr.get(
        ir.FunctionType.get([a.type for a in block.arguments], [])
    )
    entry.arg_attrs = ir.ArrayAttr.get([*entry.arg_attrs, ir.DictAttr.get({})])
    if "res_attrs" in entry.attributes:
        del entry.attributes["res_attrs"]

    with ir.InsertionPoint(ret):
        initial = ir.Operation.create(
            "bufferization.to_tensor",
            operands=[dest],
            results=[ty],
            attributes={"restrict": ir.UnitAttr.get(), "writable": ir.UnitAttr.get()},
        ).result

        if dims is None:
            result = arith.addf(initial, value)
        else:
            reduction = ir.Operation.create(
                "linalg.reduce",
                operands=[value, initial],
                results=[ty],
                attributes={"dimensions": dims},
                regions=1,
            )
            body = reduction.regions[0].blocks.append(ty.element_type, ty.element_type)
            with ir.InsertionPoint(body):
                sample, accumulator = body.arguments
                ir.Operation.create("linalg.yield", operands=[arith.addf(accumulator, sample)])
            result = reduction.result

        ir.Operation.create(
            "bufferization.materialize_in_destination",
            operands=[result, dest],
            attributes={"writable": ir.UnitAttr.get()},
        )
        func.ReturnOp([])
    ret.operation.erase()
