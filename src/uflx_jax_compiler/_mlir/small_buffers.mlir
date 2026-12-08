// Unroll small local buffers and packed output writes before lowering the remaining loops.
module attributes {transform.with_named_sequence} {
  transform.named_sequence private @small_buffer(%op: !transform.any_op {transform.readonly},
                                                 %cost: !transform.param<i64> {transform.readonly})
      -> (!transform.any_op, !transform.param<i64>) {
    transform.match.operation_name %op ["linalg.generic", "linalg.fill"] : !transform.any_op
    // At most 4 × 4 copies of a body containing at most 24 operations.
    %limit = transform.param.constant 24 : i64 -> !transform.param<i64>
    transform.match.param.cmpi le %cost, %limit : !transform.param<i64>
    %dest, %sizes = transform.match.structured %op
        : (!transform.any_op) -> (!transform.any_op, !transform.param<i64>) {
    ^bb0(%s: !transform.any_op):
      %one = transform.param.constant 1 : i64 -> !transform.param<i64>
      %two = transform.param.constant 2 : i64 -> !transform.param<i64>
      %four = transform.param.constant 4 : i64 -> !transform.param<i64>
      %rank = transform.match.structured.rank %s : (!transform.any_op) -> !transform.param<i64>
      transform.match.param.cmpi ge %rank, %one : !transform.param<i64>
      transform.match.param.cmpi le %rank, %two : !transform.param<i64>
      %first = transform.match.structured.dim %s[0] : (!transform.any_op) -> !transform.param<i64>
      %last = transform.match.structured.dim %s[-1] : (!transform.any_op) -> !transform.param<i64>
      transform.match.param.cmpi ge %first, %one : !transform.param<i64>
      transform.match.param.cmpi le %first, %four : !transform.param<i64>
      transform.match.param.cmpi ge %last, %one : !transform.param<i64>
      transform.match.param.cmpi le %last, %four : !transform.param<i64>
      %n = transform.match.structured.num_inits %s : (!transform.any_op) -> !transform.param<i64>
      transform.match.param.cmpi eq %n, %one : !transform.param<i64>
      %out = transform.match.structured.init %s[0] {permutation} : (!transform.any_op) -> !transform.any_op
      %dims = transform.match.structured.dim %s[all] {parallel}
          : (!transform.any_op) -> !transform.param<i64>
      transform.match.structured.yield %out, %dims : !transform.any_op, !transform.param<i64>
    }
    transform.match.operation_name %dest ["memref.alloca"] : !transform.any_op
    transform.yield %op, %sizes : !transform.any_op, !transform.param<i64>
  }

  // A packed update writes the destination in its scalar body and has no tensor inits.
  transform.named_sequence private @small_output(%op: !transform.any_op {transform.readonly},
                                                 %cost: !transform.param<i64> {transform.readonly})
      -> (!transform.any_op, !transform.param<i64>) {
    transform.match.operation_name %op ["linalg.generic"] : !transform.any_op
    %limit = transform.param.constant 64 : i64 -> !transform.param<i64>
    transform.match.param.cmpi le %cost, %limit : !transform.param<i64>
    %sizes = transform.match.structured %op : (!transform.any_op) -> !transform.param<i64> {
    ^bb0(%s: !transform.any_op):
      %n = transform.match.structured.num_inits %s : (!transform.any_op) -> !transform.param<i64>
      %zero = transform.param.constant 0 : i64 -> !transform.param<i64>
      transform.match.param.cmpi eq %n, %zero : !transform.param<i64>
      %rank = transform.match.structured.rank %s : (!transform.any_op) -> !transform.param<i64>
      %four = transform.param.constant 4 : i64 -> !transform.param<i64>
      transform.match.param.cmpi eq %rank, %four : !transform.param<i64>
      %dims = transform.match.structured.dim %s[all] {parallel}
          : (!transform.any_op) -> !transform.param<i64>
      transform.match.structured.yield %dims : !transform.param<i64>
    }
    %one = transform.param.constant 1 : i64 -> !transform.param<i64>
    %four = transform.param.constant 4 : i64 -> !transform.param<i64>
    %lower = transform.merge_handles %one, %one, %one, %one : !transform.param<i64>
    %upper = transform.merge_handles %four, %four, %four, %four : !transform.param<i64>
    transform.match.param.cmpi ge %sizes, %lower : !transform.param<i64>
    transform.match.param.cmpi le %sizes, %upper : !transform.param<i64>
    transform.yield %op, %sizes : !transform.any_op, !transform.param<i64>
  }

  // Return the matched operation so conversion happens after the matcher has finished walking it.
  transform.named_sequence private @select(%op: !transform.any_op {transform.readonly},
                                            %sizes: !transform.param<i64> {transform.readonly})
      -> (!transform.any_op, !transform.param<i64>) {
    transform.yield %op, %sizes : !transform.any_op, !transform.param<i64>
  }

  transform.named_sequence @schedule_small_buffers(%root: !transform.any_op {transform.readonly}) {
    %candidates = transform.structured.match ops{["linalg.generic", "linalg.fill"]} in %root
        : (!transform.any_op) -> !transform.any_op
    transform.foreach %candidates : !transform.any_op {
    ^bb0(%op: !transform.any_op):
      %body = transform.structured.match in %op : (!transform.any_op) -> !transform.any_op
      %cost = transform.num_associations %body : (!transform.any_op) -> !transform.param<i64>
      %current, %selected, %sizes = transform.foreach_match restrict_root flatten_results in %op, %cost
          @small_buffer -> @select, @small_output -> @select : (!transform.any_op, !transform.param<i64>)
          -> (!transform.any_op, !transform.any_op, !transform.param<i64>)
      transform.foreach %selected : !transform.any_op {
      ^bb0(%target: !transform.any_op):
        %loops = transform.structured.convert_to_loops %target : (!transform.any_op) -> !transform.any_op
        transform.annotate %loops "uflx.trip_count" = %sizes : !transform.any_op, !transform.param<i64>
        transform.yield
      }
      transform.yield
    }
    // Each loop carries its own static extent, including rectangular loop nests.
    %two = transform.structured.match ops{["scf.for"]} attributes{uflx.trip_count = 2 : i64} in %root
        : (!transform.any_op) -> !transform.any_op
    transform.loop.unroll %two {factor = 2 : i64} : !transform.any_op
    %three = transform.structured.match ops{["scf.for"]} attributes{uflx.trip_count = 3 : i64} in %root
        : (!transform.any_op) -> !transform.any_op
    transform.loop.unroll %three {factor = 3 : i64} : !transform.any_op
    %four = transform.structured.match ops{["scf.for"]} attributes{uflx.trip_count = 4 : i64} in %root
        : (!transform.any_op) -> !transform.any_op
    transform.loop.unroll %four {factor = 4 : i64} : !transform.any_op
    transform.yield
  }
}
