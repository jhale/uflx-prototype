"""(Very basic) local algebraic simplification of symbolic expressions."""

from ..nodes import (
    AbstractExpression,
    BroadcastTo,
    ComponentTensor,
    Division,
    Float,
    Gradient,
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
        case _:
            return node


def simplify(expression: AbstractExpression) -> AbstractExpression:
    """Remove algebraic zeros and unit factors from a symbolic expression.

    This opt-in pass assumes defined, finite operands and nonzero divisors.
    It need not preserve floating-point exceptions or the sign of zero.
    """
    return rewrite(expression, _simplify)
