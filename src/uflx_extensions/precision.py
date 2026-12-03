"""Represent precision choices as explicit conversions in an expression."""

from collections.abc import Callable, Mapping
from typing import final

import numpy as np
from typing_extensions import override

from uflx.algorithms import map_values, memoized
from uflx.nodes import (
    Absolute,
    AbstractDomain,
    AbstractExpression,
    AbstractTopology,
    BroadcastTo,
    ComponentTensor,
    Conjugate,
    Determinant,
    Division,
    Float,
    ImaginaryPart,
    Index,
    Indexed,
    IndexSum,
    Integer,
    Inverse,
    Logarithm,
    Power,
    Product,
    RealPart,
    SquareRoot,
    Sum,
    Tensor,
)
from uflx.typing import ArgumentSpaces, ExpressionScalarType, Extent

__all__ = ["Convert", "apply_precision", "at_precision", "convert_format"]


@final
class Convert(AbstractExpression):
    """Convert a real expression to a concrete floating-point representation."""

    identifier = "uflx_extensions.Convert"
    is_terminal = False
    is_pointwise = True
    requires_matching_domains = False
    value_fields = ("operand",)
    index_fields = labels = binding_fields = scope = commuting = ()
    operand: AbstractExpression
    dtype_name: str

    @property
    @override
    def dtype(self) -> np.dtype:
        return np.dtype(self.dtype_name)

    @property
    def scalar_type(self) -> ExpressionScalarType:
        return self.operand.scalar_type

    @property
    def domain(self) -> AbstractDomain | AbstractTopology | None:
        return self.operand.domain

    @property
    def argument_spaces(self) -> ArgumentSpaces:
        return self.operand.argument_spaces

    @property
    def free_indices(self) -> tuple[tuple[Index, Extent], ...]:
        return self.operand.free_indices

    @property
    def value_shape(self) -> tuple[Extent, ...]:
        return self.operand.value_shape

    @override
    def _validate(self) -> None:
        if self.scalar_type != "real" or self.dtype_name not in ("float32", "float64"):
            raise TypeError("conversion requires a real expression and float32 or float64")


def convert_format(expression: AbstractExpression, dtype: np.dtype | type[np.generic]) -> Convert:
    """Cast the value of a real expression to the destination format.

    For floating-point inputs this is the IEEE 754 format conversion
    (``convertFormat``). Use ``np.float32`` for binary32 or ``np.float64``
    for binary64. For example, with binary32 arrays ``a`` and ``b``,
    the following expression accumulates their binary32 products in binary64::

        index_sum(convert_format(a[i] * b[i], np.float64), (i,))

    To multiply in binary64 as well, cast both operands before multiplication.
    """
    if dtype is None:
        raise TypeError("conversion requires float32 or float64")
    name = np.dtype(dtype).name
    if isinstance(expression, Convert) and expression.dtype_name == name:
        return expression
    return Convert(expression, name)


def at_precision(expression: AbstractExpression, dtype: np.dtype | type[np.generic]) -> Convert:
    """Insert casts to evaluate the enclosed real arithmetic and tensor operations in one format.

    Terminal values are converted on entry. An explicit conversion or nested
    precision scope supplies its result to the enclosing computation.
    For example, ``at_precision(a * b, dtype)`` converts both operands before
    multiplying. Apply this pass to algebraic expressions after lowering
    derivatives and integrals to the operations whose precision you want to set.
    """

    @memoized
    def lower(
        visit: Callable[[AbstractExpression], AbstractExpression], node: AbstractExpression
    ) -> AbstractExpression:
        if node.is_terminal or isinstance(node, Convert):
            return convert_format(node, dtype)
        if isinstance(node, IndexSum):
            # Round the summand before reduction, including a product lowered as a contraction.
            return IndexSum(convert_format(visit(node.expression), dtype), node.indices)
        if isinstance(node, Power) and (
            isinstance(node.exponent, Integer)
            or (isinstance(node.exponent, Float) and node.exponent.value == 0)
        ):
            # Keep the evaluator's literal-power rules, including the derivative at zero.
            return Power(visit(node.base), node.exponent)
        if isinstance(
            node,
            (
                Absolute,
                BroadcastTo,
                ComponentTensor,
                Conjugate,
                Determinant,
                Division,
                ImaginaryPart,
                Indexed,
                Inverse,
                Logarithm,
                Power,
                Product,
                RealPart,
                SquareRoot,
                Sum,
                Tensor,
            ),
        ):
            return map_values(node, visit)
        raise TypeError(f"at_precision has no evaluation rule for {type(node).__name__}")

    return convert_format(lower(expression), dtype)


def apply_precision(
    expression: AbstractExpression,
    properties: Mapping[AbstractExpression, Mapping[str, np.dtype | type[np.generic]]],
) -> AbstractExpression:
    """Return a new expression with conversions at selected operations.

    On a Product, compute_dtype converts both operands before multiplication.
    On an IndexSum, accumulator_dtype converts each summand before reduction.
    Both accept float32 or float64 and produce a result in the selected dtype.
    Keys select all uses of a node among the expression's value operands.
    """
    if len(properties) == 0:
        return expression
    pending = dict(properties)

    @memoized
    def lower(
        visit: Callable[[AbstractExpression], AbstractExpression], node: AbstractExpression
    ) -> AbstractExpression:
        options = pending.pop(node, {})
        if len(options) == 0:
            return map_values(node, visit)
        if isinstance(node, Product):
            name = "compute_dtype"
        elif isinstance(node, IndexSum):
            name = "accumulator_dtype"
        else:
            raise ValueError(f"unsupported precision properties for {type(node).__name__}")
        if set(options) != {name}:
            raise ValueError(f"{type(node).__name__} accepts only {name}")
        dtype = options[name]
        if isinstance(node, Product):
            # Keep the multiply as one operation even inside a larger contraction.
            left = convert_format(visit(node.first), dtype)
            right = convert_format(visit(node.second), dtype)
            return convert_format(Product(left, right), dtype)
        return IndexSum(convert_format(visit(node.expression), dtype), node.indices)

    result = lower(expression)
    if len(pending) > 0:
        raise ValueError("precision override outside the expression's value operands", *pending)
    return result
