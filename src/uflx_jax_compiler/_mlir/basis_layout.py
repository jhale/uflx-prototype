"""Store constant basis tables with contiguous matrix-row and column accesses."""

import numpy as np
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import arith

from .contractions import _contraction, _map, _maps, _zeroed


def permute_constant(value, order):
    """Materialize the chosen layout in the constant pool at compile time."""
    data = np.asarray(value.owner.attributes["value"]).transpose(order).copy()
    attr = ir.DenseElementsAttr.get(data)
    return arith.constant(attr.type, attr)


def _permute_access(mapping, order):
    access = mapping.value
    return ir.AffineMapAttr.get(
        ir.AffineMap.get(access.n_dims, 0, [access.results[i] for i in order])
    )


def _permute_result(op, order):
    """Update a contraction's destination and its output indexing map together."""
    with ir.InsertionPoint(op):
        dest = _zeroed([op.result.type.shape[i] for i in order], op)
    op.operands[2] = dest
    op.result.set_type(dest.type)
    maps = _maps(op)
    maps[-1] = _permute_access(maps[-1], order)
    op.attributes["indexing_maps"] = ir.ArrayAttr.get(maps)


def transpose_basis_tables(entry):
    """Match the two broadcasts of B[i,q] and B[j,q] feeding matrix assembly."""
    maps = {
        ir.AffineMap.get(3, 0, [ir.AffineDimExpr.get(axis), ir.AffineDimExpr.get(2)])
        for axis in (0, 1)
    }
    for const in list(entry.entry_block.operations):
        if const.operation.name != "arith.constant" or not isinstance(
            const.result.type, ir.RankedTensorType
        ):
            continue
        ty = const.result.type
        if ty.rank != 2 or str(ty.element_type) not in {"f32", "f64"} or min(ty.shape) <= 1:
            continue

        broadcasts = []
        seen = set()
        for use in const.result.uses:
            op = use.owner
            if op.operation.name != "linalg.generic" or use.operand_number != 0:
                continue
            indexing = list(op.attributes["indexing_maps"])
            if len(indexing) != 2 or indexing[0].value not in maps:
                continue
            seen.add(indexing[0].value)
            broadcasts.append((op, indexing))
        if seen != maps:
            continue

        with ir.InsertionPoint(const):
            table = permute_constant(const.result, (1, 0))
        for op, indexing in broadcasts:
            indexing[0] = _permute_access(indexing[0], (1, 0))
            op.attributes["indexing_maps"] = ir.ArrayAttr.get(indexing)
            op.operands[0] = table


def layout_contraction_tables(entry):
    """Make the free row/column index contiguous when streaming a matrix row."""
    for op in list(entry.entry_block.operations):
        if "uflx.metric_product" not in op.attributes:
            continue
        row, table, _ = op.operands
        row = row.owner
        maps = _maps(op)
        # Identify the free axis unique to each argument, e.g. i and j of
        # X[i,q,c] Y[j,q,c]. The other axes keep their relative order.
        left, right = (list(m.value.results) for m in maps[:2])
        orders = []
        for access, other in ((left, right), (right, left)):
            unique = set(access).difference(other)
            if len(unique) != 1:
                break
            basis = access.index(unique.pop())
            orders.append([i for i in range(len(access)) if i != basis] + [basis])
        if len(orders) != 2:
            continue
        row_order, table_order = orders
        _permute_result(row, row_order)
        maps[0] = _permute_access(maps[0], row_order)
        if not isinstance(table, ir.BlockArgument) and table.owner.name == "arith.constant":
            with ir.InsertionPoint(op):
                op.operands[1] = permute_constant(table, table_order)
            maps[1] = _permute_access(maps[1], table_order)
        op.attributes["indexing_maps"] = ir.ArrayAttr.get(maps)


def layout_batched_rows(entry):
    """Store a reused batch of rows in the traversal order of its constant table."""
    for op in list(entry.entry_block.operations):
        if op.operation.name != "linalg.generic" or len(op.results) != 1:
            continue
        outer = _contraction(op.result)
        if outer is None or outer.operands[0] != outer.operands[1]:
            continue
        rows = outer.operands[0]
        row = _contraction(rows)
        if row is None or any(use.owner.operation != outer for use in rows.uses):
            continue
        table = row.operands[0]
        if isinstance(table, ir.BlockArgument) or table.owner.name != "arith.constant":
            continue
        # The contraction computes R[q,i,c] = sum_r B[i,q,r] K[q,r,c].
        # Keep i,q in table order in both the temporary and the producer loop.
        maps = _maps(row)
        if maps != [_map(4, (1, 0, 3)), _map(4, (0, 3, 2)), _map(4, (0, 1, 2))]:
            continue
        order = (1, 0, 2)
        _permute_result(row, order)
        row.attributes["uflx.table_order"] = ir.UnitAttr.get()
        accesses = _maps(outer)
        accesses[:2] = [_permute_access(m, order) for m in accesses[:2]]
        outer.attributes["indexing_maps"] = ir.ArrayAttr.get(accesses)


def pack_result_axes(entry):
    """Copy a collapsed result into its packed layout with explicit indices."""
    ret = list(entry.entry_block.operations)[-1]
    for i, value in enumerate(ret.operands):
        if isinstance(value, ir.BlockArgument) or value.owner.name != "tensor.collapse_shape":
            continue
        collapse = value.owner
        source = collapse.operands[0]
        ty = value.type
        # A memref.collapse_shape returned as a buffer copy survives alias folding
        # and cannot be translated to EmitC. Expose the packed write before bufferization.
        indices = []
        for group in collapse.attributes["reassociation"]:
            first, *rest = map(int, group)
            index = ir.AffineDimExpr.get(first)
            for dim in rest:
                index = index * source.type.shape[dim] + ir.AffineDimExpr.get(dim)
            indices.append(index)
        rank = source.type.rank
        inputs = ir.AffineMap.get_identity(rank)
        output = ir.AffineMap.get(rank, 0, indices)
        with ir.InsertionPoint(ret):
            dest = ir.Operation.create("tensor.empty", results=[ty]).result
            copy = ir.Operation.create(
                "linalg.generic",
                operands=[source, dest],
                results=[ty],
                attributes={
                    "indexing_maps": ir.ArrayAttr.get(
                        [ir.AffineMapAttr.get(m) for m in (inputs, output)]
                    ),
                    "iterator_types": ir.ArrayAttr.get(
                        [ir.Attribute.parse("#linalg.iterator_type<parallel>")] * rank
                    ),
                    "operandSegmentSizes": ir.DenseI32ArrayAttr.get([1, 1]),
                },
                regions=1,
            )
            body = copy.regions[0].blocks.append(ty.element_type, ty.element_type)
            with ir.InsertionPoint(body):
                ir.Operation.create("linalg.yield", operands=[body.arguments[0]])
        ret.operands[i] = copy.result
