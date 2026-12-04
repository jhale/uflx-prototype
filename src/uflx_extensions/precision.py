"""Represent precision choices as explicit conversions in an expression."""

from typing import final

import numpy as np
from typing_extensions import override

from uflx.nodes import AbstractDomain, AbstractExpression, AbstractTopology, Index
from uflx.typing import ArgumentSpaces, ExpressionScalarType, Extent, dtype_kind

__all__ = ["Convert", "convert_format"]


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
        if self.scalar_type != "real" or dtype_kind(self.dtype) != "f":
            raise TypeError(
                "conversion requires a real expression and a real floating-point format"
            )
        if self.dtype.name != self.dtype_name:
            raise TypeError("conversion nodes require a canonical dtype name")


def convert_format(expression: AbstractExpression, dtype: np.dtype | type[np.generic]) -> Convert:
    """Cast the value of a real expression to the destination format.

    Use ``np.float32`` and ``np.float64`` for IEEE 754 binary32 and binary64
    format conversions (``convertFormat``). Any real floating-point format
    registered by NumPy or ml_dtypes can be the destination. Execution depends
    on backend support. For example, with binary32 arrays ``a`` and ``b``,
    the following expression accumulates their binary32 products in binary64::

        index_sum(convert_format(a[i] * b[i], np.float64), (i,))

    To multiply in binary64 as well, cast both operands before multiplication::

        x = convert_format(a[i], np.float64)
        y = convert_format(b[i], np.float64)
        index_sum(x * y, (i,))
    """
    if dtype is None:
        raise TypeError("conversion requires a real floating-point format")
    name = np.dtype(dtype).name
    if isinstance(expression, Convert) and expression.dtype_name == name:
        return expression
    return Convert(expression, name)
