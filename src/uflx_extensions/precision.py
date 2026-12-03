"""Represent precision choices as explicit conversions in an expression."""

from collections.abc import Callable, Mapping
from typing import final

import numpy as np
from typing_extensions import override

from uflx.algorithms import map_values, memoized
from uflx.nodes import (
    AbstractDomain,
    AbstractExpression,
    AbstractTopology,
    Index,
    IndexSum,
    Product,
)
from uflx.typing import ArgumentSpaces, ExpressionScalarType, Extent

__all__ = ["Convert", "apply_precision", "convert_precision"]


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


def convert_precision(
    expression: AbstractExpression, dtype: np.dtype | type[np.generic]
) -> Convert:
    """Convert a real expression to float32 or float64."""
    if dtype is None:
        raise TypeError("conversion requires float32 or float64")
    name = np.dtype(dtype).name
    if isinstance(expression, Convert) and expression.dtype_name == name:
        return expression
    return Convert(expression, name)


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
            left = convert_precision(visit(node.first), dtype)
            right = convert_precision(visit(node.second), dtype)
            return convert_precision(Product(left, right), dtype)
        return IndexSum(convert_precision(visit(node.expression), dtype), node.indices)

    result = lower(expression)
    if len(pending) > 0:
        raise ValueError("precision override outside the expression's value operands", *pending)
    return result
