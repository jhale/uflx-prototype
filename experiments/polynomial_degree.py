# SPDX-License-Identifier: MIT
"""Exploratory polynomial bounds on a single Cartesian domain."""

from functools import cache
from math import inf

from uflx import nodes, passes
from uflx._src.linearity import is_zero, linear_operands


def degree(expression, bounds, dimension):
    """Estimate (total, axis1, ...) for a Cartesian integrand after expanding applications.

    Supply a total degree for P fields and per-axis bounds for Q fields.
    None means unknown. A tuple of negative infinities denotes a known zero.
    Assume defined expressions and coordinate-independent index ranges.
    """
    if dimension < 1:
        raise ValueError("Expected a positive coordinate dimension")

    @cache
    def structural_zero(e):
        if is_zero(e):
            return True

        if e.is_terminal or isinstance(e, nodes.Operator) or e.scalar_type == "boolean":
            return False

        if isinstance(e, nodes.Division) and structural_zero(e.denominator):
            return False

        if isinstance(e, nodes.Determinant) and structural_zero(e.matrix):
            return e.matrix.value_shape[0] != 0

        groups, _ = linear_operands(e)
        return any(group and all(map(structural_zero, group)) for group in groups)

    constant = (0,) * (dimension + 1)
    zero = (-inf,) * (dimension + 1)

    def combine(op, items):
        ds = tuple(items)
        if op is sum and zero in ds:
            return zero
        if None in ds or not ds:
            return None
        return tuple(op(axis) for axis in zip(*ds, strict=True))

    def derivative(x, i):
        p = visit(x)
        if p is None:
            return None
        total = p[0] - 1
        axes = tuple(min(total, n - (j == i)) for j, n in enumerate(p[1:]))
        if min(axes) < 0:
            return zero
        return (min(total, sum(axes)), *axes)

    def field_bound(field, size):
        n = bounds[field]
        if isinstance(n, int) and n >= 0:
            return n

        if (
            isinstance(n, tuple)
            and len(n) == size
            and all(isinstance(k, int) and k >= 0 for k in n)
        ):
            return n

        raise ValueError("Expected a nonnegative P degree or one Q bound per axis")

    @cache
    def visit(e):
        if structural_zero(e):
            return zero
        if e in bounds:
            n = field_bound(e, dimension)
            return (n,) * (dimension + 1) if isinstance(n, int) else (sum(n), *n)

        match e:
            case nodes.Integer() | nodes.Float() | nodes.Complex():
                return constant
            case nodes.Variable():
                return constant if e.domain is None and not e.argument_spaces else None
            case nodes.Absolute(x):
                p = visit(x)
                return p if p in (zero, constant) else None
            case nodes.Application(
                nodes.Variable() as field, point=nodes.AbstractExpression() as point
            ) if field in bounds:
                if len(point.value_shape) != 1 or not isinstance(point.value_shape[0], int):
                    return None
                components = [visit(point[i]) for i in range(point.value_shape[0])]
                if None in components:
                    return None
                n = field_bound(field, len(components))
                if isinstance(n, int):
                    return tuple(n * max(0, *axis) for axis in zip(*components, strict=True))
                return tuple(
                    sum(k * max(0, p) for k, p in zip(n, axis, strict=True))
                    for axis in zip(*components, strict=True)
                )
            case nodes.Restriction(is_identity=True):
                return (1,) * (dimension + 1)
            case nodes.Indexed(x, indices):
                if any(isinstance(i, nodes.AbstractExpression) for i in indices):
                    return None
                if isinstance(x, nodes.Gradient):
                    return derivative(x.expression, indices[-1])
                if (
                    isinstance(x, nodes.Restriction)
                    and x.is_identity
                    and isinstance(indices[0], int)
                ):
                    return (1, *(int(indices[0] == j) for j in range(dimension)))
                if (
                    isinstance(x, nodes.Tensor)
                    and len(indices) == 1
                    and isinstance(indices[0], int)
                ):
                    return visit(x.entries[indices[0]])
                return visit(x)
            case nodes.Gradient(x) | nodes.Divergence(x) | nodes.Curl(x):
                return derivative(x, None)
            case nodes.Division(x, y):
                return visit(x) if visit(y) == constant else None
            case nodes.Power(x, nodes.Integer(k)) if k >= 0:
                if k == 0:
                    return constant
                p = visit(x)
                return None if p is None else tuple(k * n for n in p)
            case nodes.Determinant(A) if not isinstance(A, nodes.Tensor):
                n = A.value_shape[0]
                if n == 0:
                    return constant
                p = visit(A)
                return None if p is None else tuple(n * k for k in p)
            case (
                nodes.Sum()
                | nodes.Product()
                | nodes.Tensor()
                | nodes.ComponentTensor()
                | nodes.IndexSum()
                | nodes.Determinant()
                | nodes.Conjugate()
                | nodes.RealPart()
                | nodes.ImaginaryPart()
            ):
                groups, _ = linear_operands(e)
                return combine(sum, (combine(max, map(visit, g)) for g in groups))
            case _:
                return None

    return visit(passes.expand_applications(expression))
