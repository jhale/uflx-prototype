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
            access = indexing[0].value
            indexing[0] = ir.AffineMapAttr.get(ir.AffineMap.get(3, 0, list(access.results)[::-1]))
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
        accesses = [list(m.value.results) for m in maps[:2]]
        free = [set(a) - set(b) for a, b in (accesses, accesses[::-1])]
        if any(len(axes) != 1 for axes in free):
            continue
        orders = []
        for access, unique in zip(accesses, free, strict=True):
            basis = access.index(next(iter(unique)))
            orders.append([i for i in range(len(access)) if i != basis] + [basis])

        def permute(m, order):
            return ir.AffineMapAttr.get(
                ir.AffineMap.get(m.value.n_dims, 0, [m.value.results[i] for i in order])
            )

        with ir.InsertionPoint(row):
            dest = _zeroed([row.result.type.shape[i] for i in orders[0]], row)
        row.operands[2] = dest
        row.result.set_type(dest.type)
        row_maps = _maps(row)
        row_maps[-1] = permute(row_maps[-1], orders[0])
        row.attributes["indexing_maps"] = ir.ArrayAttr.get(row_maps)
        maps[0] = permute(maps[0], orders[0])
        if not isinstance(table, ir.BlockArgument) and table.owner.name == "arith.constant":
            with ir.InsertionPoint(op):
                op.operands[1] = permute_constant(table, orders[1])
            maps[1] = permute(maps[1], orders[1])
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
        accesses = _maps(outer)

        def swap_first_pair(m):
            i, j, c = m.value.results
            return ir.AffineMapAttr.get(ir.AffineMap.get(m.value.n_dims, 0, [j, i, c]))

        q, i, c = rows.type.shape
        with ir.InsertionPoint(row):
            dest = _zeroed([i, q, c], row)
        row.operands[2] = dest
        rows.set_type(dest.type)
        maps[-1] = swap_first_pair(maps[-1])
        row.attributes["indexing_maps"] = ir.ArrayAttr.get(maps)
        row.attributes["uflx.table_order"] = ir.UnitAttr.get()
        accesses[:2] = [swap_first_pair(m) for m in accesses[:2]]
        outer.attributes["indexing_maps"] = ir.ArrayAttr.get(accesses)
