// Schedule tensor reductions after elementwise fusion, before bufferization.
module attributes {transform.with_named_sequence} {
  // Expose destination-style sums to elementwise fusion and loop interchange.
  transform.named_sequence @generalize_reductions(%root: !transform.any_op {transform.readonly}) {
    %sums = transform.structured.match ops{["linalg.reduce"]} in %root
        : (!transform.any_op) -> !transform.any_op
    %generic = transform.structured.generalize %sums : (!transform.any_op) -> !transform.any_op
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
      %tile, %k, %i, %j = transform.structured.tile_using_for %op tile_sizes [1, 1, 1]
          : (!transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op, !transform.any_op)
      %component, %inner = transform.structured.fuse_into_containing_op %producer into %j
          : (!transform.any_op, !transform.any_op) -> (!transform.any_op, !transform.any_op)
      %fill, %loop = transform.structured.fuse_into_containing_op %init into %inner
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
