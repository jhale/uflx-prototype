"""Form a weighted measure on the point axis of a UFLx quadrature sum."""

from jaxlib.mlir import ir
from jaxlib.mlir.dialects import stablehlo as hlo


def _producer(value, name):
    if not isinstance(value, ir.BlockArgument) and value.owner.name == name:
        return value.owner
    return None


def _point_vector(value, axis):
    """Peel broadcasts only when the original vector varies along this reduction axis."""
    size = value.type.shape[axis]
    while value.type.rank > 1:
        broadcast = _producer(value, "stablehlo.broadcast_in_dim")
        if broadcast is None:
            return None
        dims = list(broadcast.attributes["broadcast_dimensions"])
        if axis not in dims:
            return None
        axis = dims.index(axis)
        value = broadcast.operands[0]
    return value if value.type.shape == [size] else None


def fold_quadrature_measure(module):
    def rewrite(op):
        if op.name != "stablehlo.reduce":
            return ir.WalkResult.ADVANCE
        attrs = op.attributes
        if "mhlo.frontend_attributes" not in attrs:
            return ir.WalkResult.ADVANCE
        tags = attrs["mhlo.frontend_attributes"]
        if "uflx_quadrature" in tags and tags["uflx_quadrature"].value == "true":
            _weight_samples(op)
        return ir.WalkResult.ADVANCE

    module.operation.walk(rewrite)


def _weight_samples(reduction):
    dims = list(reduction.attributes["dimensions"])
    weighted = _producer(reduction.operands[0], "stablehlo.multiply")
    if len(dims) != 1 or weighted is None:
        return
    (axis,) = dims
    weights = _point_vector(weighted.operands[0], axis)
    sample = _producer(weighted.operands[1], "stablehlo.multiply")
    if weights is None or sample is None:
        return
    for i, operand in enumerate(sample.operands):
        density = _point_vector(operand, axis)
        if density is None or density.type != weights.type:
            continue
        absolute = _producer(density, "stablehlo.abs")
        if absolute is None or _producer(absolute.operands[0], "uflx.det") is None:
            continue
        with ir.InsertionPoint(reduction):
            measure = hlo.multiply(weights, density)
            scale = hlo.broadcast_in_dim(operand.type, measure, [axis])
            reduction.operands[0] = hlo.multiply(sample.operands[1 - i], scale)
        return
