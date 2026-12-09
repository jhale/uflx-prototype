// Schedule tensor reductions after elementwise fusion, before bufferization.
module attributes {transform.with_named_sequence} {
  // Expose destination-style sums to elementwise fusion and loop interchange.
  transform.named_sequence @generalize_reductions(%root: !transform.any_op {transform.readonly}) {
    %rows = transform.structured.match ops{["linalg.generic"]} attributes{uflx.table_order} in %root
        : (!transform.any_op) -> !transform.any_op
    %table_order = transform.structured.interchange %rows iterator_interchange = [1, 0, 2, 3]
        : (!transform.any_op) -> !transform.any_op
    %sums = transform.structured.match ops{["linalg.reduce", "linalg.matmul"]} in %root
        : (!transform.any_op) -> !transform.any_op
    %generic = transform.structured.generalize %sums : (!transform.any_op) -> !transform.any_op
    transform.yield
  }

  // Keep a vector of pointwise products (e.g. weight * |det J|) when its
  // consumer broadcasts it across basis axes. Fusion would repeat the product
  // and its geometry operands for each basis entry.
  transform.named_sequence private @broadcast_point_product(%mul: !transform.any_op {transform.readonly})
      -> !transform.any_op {
    transform.match.operation_name %mul ["arith.mulf"] : !transform.any_op
    %points = transform.get_parent_op %mul : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %points ["linalg.generic"] : !transform.any_op
    %broadcast = transform.match.structured %points : (!transform.any_op) -> !transform.any_op {
    ^bb0(%s: !transform.any_op):
      %one = transform.param.constant 1 : i64 -> !transform.param<i64>
      %rank = transform.match.structured.rank %s : (!transform.any_op) -> !transform.param<i64>
      transform.match.param.cmpi eq %rank, %one : !transform.param<i64>
      transform.match.structured.dim %s[0] {parallel} : !transform.any_op
      %user = transform.match.structured.result %s[0] single : (!transform.any_op) -> !transform.any_op
      transform.match.structured.yield %user : !transform.any_op
    }
    transform.match.operation_name %broadcast ["linalg.generic"] : !transform.any_op
    transform.match.structured %broadcast : !transform.any_op {
    ^bb0(%s: !transform.any_op):
      %one = transform.param.constant 1 : i64 -> !transform.param<i64>
      %rank = transform.match.structured.rank %s : (!transform.any_op) -> !transform.param<i64>
      transform.match.param.cmpi gt %rank, %one : !transform.param<i64>
      transform.match.structured.dim %s[all] {parallel} : !transform.any_op
      transform.match.structured.body %s {passthrough} : !transform.any_op
      transform.match.structured.yield
    }
    transform.yield %points : !transform.any_op
  }

  transform.named_sequence @reuse_points(%root: !transform.any_op {transform.readonly}) {
    %matches = transform.collect_matching @broadcast_point_product in %root
        : (!transform.any_op) -> !transform.any_op
    %points = transform.merge_handles deduplicate %matches : !transform.any_op
    %point, %q = transform.structured.tile_using_for %points tile_sizes [1]
        : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    transform.yield
  }

  transform.named_sequence private @nested_reduction(%op: !transform.any_op {transform.readonly})
      -> (!transform.any_op, !transform.any_op, !transform.any_op) {
    transform.match.operation_name %op ["linalg.generic"] : !transform.any_op
    %producer = transform.match.structured %op : (!transform.any_op) -> !transform.any_op {
    ^bb0(%s: !transform.any_op):
      transform.match.structured.dim %s[0] {reduction} : !transform.any_op
      transform.match.structured.dim %s[1, 2] {parallel} : !transform.any_op
      %input = transform.match.structured.input %s[0] {permutation}
          : (!transform.any_op) -> !transform.any_op
      transform.match.structured.yield %input : !transform.any_op
    }
    transform.match.operation_name %producer ["linalg.generic"] : !transform.any_op
    %init = transform.match.structured %producer : (!transform.any_op) -> !transform.any_op {
    ^bb0(%s: !transform.any_op):
      transform.match.structured.dim %s[0, 1, 2] {parallel} : !transform.any_op
      transform.match.structured.dim %s[3] {reduction} : !transform.any_op
      %dest = transform.match.structured.init %s[0] : (!transform.any_op) -> !transform.any_op
      transform.match.structured.yield %dest : !transform.any_op
    }
    transform.match.operation_name %init ["linalg.fill"] : !transform.any_op
    transform.yield %op, %producer, %init : !transform.any_op, !transform.any_op, !transform.any_op
  }

  transform.named_sequence private @reusable_row(%op: !transform.any_op {transform.readonly})
      -> (!transform.any_op, !transform.any_op) {
    transform.match.operation_name %op ["linalg.generic"] : !transform.any_op
    %row = transform.get_producer_of_operand %op[0] : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %row ["linalg.generic"] : !transform.any_op
    %init = transform.match.structured %row : (!transform.any_op) -> !transform.any_op {
    ^bb0(%s: !transform.any_op):
      %dest = transform.match.structured.init %s[0] : (!transform.any_op) -> !transform.any_op
      transform.match.structured.yield %dest : !transform.any_op
    }
    transform.match.operation_name %init ["linalg.fill"] : !transform.any_op
    transform.yield %row, %init : !transform.any_op, !transform.any_op
  }

  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    // Visit k first while preserving the order of every entry's reduction.
    %reductions = transform.structured.match ops{["linalg.generic"]} attributes{
      iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>,
                        #linalg.iterator_type<reduction>]} in %root
        : (!transform.any_op) -> !transform.any_op
    %ordered = transform.structured.interchange %reductions iterator_interchange = [2, 0, 1]
        : (!transform.any_op) -> !transform.any_op

    // Compute a nested component sum at its use, one (k,i,j) entry at a time.
    %ops, %producers, %inits = transform.collect_matching @nested_reduction in %root
        : (!transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op)
    transform.foreach %ops, %producers, %inits : !transform.any_op, !transform.any_op, !transform.any_op {
    ^bb0(%op: !transform.any_op, %producer: !transform.any_op, %init: !transform.any_op):
      %product = transform.structured.match ops{["linalg.generic"]} attributes{uflx.metric_product}
          in %producer : (!transform.any_op) -> !transform.any_op
      %rows, %row_inits = transform.collect_matching @reusable_row in %product
          : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
      %at_point, %k = transform.structured.tile_using_for %op tile_sizes [1, 0, 0]
          : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
      %component_tile, %point_loop = transform.structured.fuse_into_containing_op %producer into %k
          : (!transform.any_op, !transform.any_op) -> (!transform.any_op, !transform.any_op)
      %component_init, %q_loop = transform.structured.fuse_into_containing_op %init into %point_loop
          : (!transform.any_op, !transform.any_op) -> (!transform.any_op, !transform.any_op)
      transform.foreach %rows, %row_inits : !transform.any_op, !transform.any_op {
      ^bb0(%row: !transform.any_op, %init_row: !transform.any_op):
        %local, %point = transform.structured.fuse_into_containing_op %row into %q_loop
            : (!transform.any_op, !transform.any_op) -> (!transform.any_op, !transform.any_op)
        %zero, %scope = transform.structured.fuse_into_containing_op %init_row into %point
            : (!transform.any_op, !transform.any_op) -> (!transform.any_op, !transform.any_op)
        transform.yield
      }
      %tile, %i, %j = transform.structured.tile_using_for %at_point tile_sizes [0, 1, 1]
          : (!transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op)
      %component, %inner = transform.structured.fuse_into_containing_op %component_tile into %j
          : (!transform.any_op, !transform.any_op) -> (!transform.any_op, !transform.any_op)
      %fill, %loop = transform.structured.fuse_into_containing_op %component_init into %inner
          : (!transform.any_op, !transform.any_op) -> (!transform.any_op, !transform.any_op)
      %slices = transform.structured.match ops{["tensor.insert_slice"]} in %loop
          : (!transform.any_op) -> !transform.any_op
      %copies = transform.structured.insert_slice_to_copy %slices
          : (!transform.any_op) -> !transform.any_op
      transform.yield
    }
    transform.yield
  }
}
