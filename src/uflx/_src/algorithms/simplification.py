"""Local algebraic simplification of symbolic expressions."""

from collections.abc import Container

from ..nodes import (
    AbstractExpression,
    BroadcastTo,
    ComponentTensor,
    Division,
    Float,
    Gradient,
    Index,
    Indexed,
    IndexSum,
    Integer,
    Product,
    PullBack,
    Sum,
    Zero,
)
from .rewriting import rewrite, zero_like


def _zero(value: AbstractExpression) -> bool:
    return isinstance(value, Zero) or (isinstance(value, (Integer, Float)) and value.value == 0)


def _symmetric_terms(
    expr: AbstractExpression, indices: tuple[Index, ...], bindings: Container[object]
) -> tuple[Sum, float] | None:
    """Recognize X[i,j] + X[j,i], optionally multiplied by one half."""
    scale = 1.0
    if isinstance(expr, Product) and expr not in bindings:
        for scalar, value in ((expr.first, expr.second), (expr.second, expr.first)):
            if isinstance(scalar, Float) and scalar.value == 0.5 and scalar not in bindings:
                expr, scale = value, 0.5
                break
    if not isinstance(expr, Sum) or expr in bindings:
        return None
    a, b = expr.first, expr.second
    if (
        isinstance(a, Indexed)
        and isinstance(b, Indexed)
        and a not in bindings
        and b not in bindings
        and a.expression == b.expression
        and a.indices == b.indices[::-1]
        and a.indices in (indices, indices[::-1])
        and set(indices).isdisjoint(dict(a.expression.free_indices))
    ):
        return expr, scale
    return None


def symmetric_contraction_operands(
    node: IndexSum, bindings: Container[object] = ()
) -> tuple[float, AbstractExpression, Sum] | None:
    """Use transpose invariance of a full contraction of two symmetric sums."""
    if len(node.indices) != 2 or not isinstance(node.expression, Product):
        return None
    product = node.expression
    if product.scalar_type != "real" or product in bindings:
        return None
    left = _symmetric_terms(product.first, node.indices, bindings)
    right = _symmetric_terms(product.second, node.indices, bindings)
    if left is None or right is None:
        return None
    # (X + Xᵀ) : (Y + Yᵀ) = 2 X : (Y + Yᵀ).
    left_sum, p = left
    right_sum, q = right
    return 2 * p * q, left_sum.first, right_sum


def _simplify(node: AbstractExpression) -> AbstractExpression:
    match node:
        case Sum(a, b) if _zero(a):
            return b
        case Sum(a, b) if _zero(b):
            return a
        case Product(Integer(1) | Float(1.0), b):
            return b
        case Product(a, Integer(1) | Float(1.0)):
            return a
        case Product(a, b) if _zero(a) or _zero(b):
            return zero_like(node, node.argument_spaces)
        case Division(a, b) if _zero(a) and not _zero(b):
            return zero_like(node, node.argument_spaces)
        case (
            BroadcastTo(a)
            | Indexed(a)
            | ComponentTensor(a)
            | IndexSum(a)
            | Gradient(a)
            | PullBack(a)
        ) if _zero(a):
            return zero_like(node, node.argument_spaces)
        case IndexSum():
            operands = symmetric_contraction_operands(node)
            if operands is None:
                return node
            scale, term, symmetric = operands
            value = IndexSum(term * symmetric, node.indices)
            return value if scale == 1 else Float(scale) * value
        case _:
            return node


def simplify(expression: AbstractExpression) -> AbstractExpression:
    """Simplify algebraic zeros, unit factors, and symmetric tensor contractions.

    This opt-in pass assumes defined, finite operands and nonzero divisors.
    It need not preserve floating-point exceptions or the sign of zero.
    """
    return rewrite(expression, _simplify)
