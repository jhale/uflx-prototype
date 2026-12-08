"""Factor a shared change of basis in tensor Linalg before loop scheduling."""

from jaxlib.mlir import ir


def _map(rank, axes):
    return ir.AffineMapAttr.get(ir.AffineMap.get(rank, 0, [ir.AffineDimExpr.get(i) for i in axes]))


def _maps(op):
    return list(op.attributes["indexing_maps"])


def _contraction(value):
    if isinstance(value, ir.BlockArgument) or value.owner.name != "linalg.generic":
        return None
    op = value.owner
    attrs = op.attributes
    if (
        "mhlo.frontend_attributes" not in attrs
        or "uflx_contraction" not in attrs["mhlo.frontend_attributes"]
    ):
        return None
    # Check the scalar region and seed as well as the maps. A tagged export may
    # have gone through caller-supplied Linalg passes.
    if len(op.operands) != 3 or len(op.results) != 1:
        return None
    block = op.regions[0].blocks[0]
    ops = list(block.operations)
    if not (
        len(ops) == 3
        and ops[0].operation.name == "arith.mulf"
        and set(ops[0].operands) == set(block.arguments[:2])
        and ops[1].operation.name == "arith.addf"
        and set(ops[1].operands) == {ops[0].result, block.arguments[2]}
        and ops[2].operands[0] == ops[1].result
    ):
        return None
    dest = op.operands[2]
    if isinstance(dest, ir.BlockArgument) or dest.owner.name != "linalg.fill":
        return None
    seed = dest.owner.operands[0]
    if (
        isinstance(seed, ir.BlockArgument)
        or seed.owner.name != "arith.constant"
        or seed.owner.attributes["value"].value != 0
    ):
        return None
    n = value.type.rank
    parallel = ir.Attribute.parse("#linalg.iterator_type<parallel>")
    reduction = ir.Attribute.parse("#linalg.iterator_type<reduction>")
    if list(attrs["iterator_types"]) != [parallel] * n + [reduction] or _maps(op)[2] != _map(
        n + 1, range(n)
    ):
        return None
    return op


def _transform(value):
    op = _contraction(value)
    if op is None:
        return None
    rank = value.type.rank
    if rank < 2:
        return None
    free = tuple(range(rank - 1))
    table, matrix, _ = op.operands
    if (
        _maps(op)[:2] == [_map(rank + 1, (*free, rank)), _map(rank + 1, (rank, rank - 1))]
        and table.type == value.type
        and matrix.type.shape == [value.type.shape[-1]] * 2
    ):
        return op


def _empty(shape, element):
    ty = ir.RankedTensorType.get(shape, element)
    return ir.Operation.create("tensor.empty", results=[ty]).result


def _zeroed(shape, template):
    fill = template.operands[2].owner.clone()
    # Make the destination before the cloned fill.
    with ir.InsertionPoint(fill):
        dest = _empty(shape, template.result.type.element_type)
    fill.operands[1] = dest
    fill.result.set_type(dest.type)
    return fill.result


def _gram(matrix, template):
    dim = matrix.type.shape[0]
    init = _zeroed([dim, dim], template)
    op = template.clone()
    op.operands[0], op.operands[1], op.operands[2] = matrix, matrix, init
    op.result.set_type(init.type)
    op.attributes["indexing_maps"] = ir.ArrayAttr.get(
        [_map(3, (0, 2)), _map(3, (1, 2)), _map(3, (0, 1))]
    )
    op.attributes["iterator_types"] = ir.ArrayAttr.get(
        list(template.attributes["iterator_types"])[-3:]
    )
    del op.attributes["mhlo.frontend_attributes"]
    return op.result


def factor_shared_transforms(entry):
    """Replace (X K)(Y K)^T by (X (K K^T))Y^T for invariant square K."""
    for candidate in list(entry.entry_block.operations):
        if len(candidate.results) != 1 or candidate.operation.name != "linalg.generic":
            continue
        outer = _contraction(candidate.result)
        if outer is None:
            continue
        lhs, rhs = (_transform(v) for v in outer.operands[:2])
        if lhs is None or rhs is None or lhs.operands[1] != rhs.operands[1]:
            continue
        maps = _maps(outer)
        reduction = ir.AffineDimExpr.get(outer.result.type.rank)
        if maps[0] == maps[1] or any(
            not m.value.is_projected_permutation or m.value.results[-1] != reduction
            for m in maps[:2]
        ):
            continue
        k = lhs.operands[1]
        y = rhs.operands[0]

        with ir.InsertionPoint(outer):
            metric = _gram(k, lhs)
            row = lhs.clone()
            row.operands[1] = metric
            del row.attributes["mhlo.frontend_attributes"]
            outer.operands[0] = row.result
            outer.operands[1] = y
            outer.attributes["uflx.metric_product"] = ir.UnitAttr.get()
