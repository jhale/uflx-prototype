# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Scalar categories in expression and function-space signatures."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, Literal, TypeAlias

import ml_dtypes
import numpy as np

if TYPE_CHECKING:
    from .expressions import AbstractExpression


NumericalScalarType: TypeAlias = Literal["real", "complex"]
ExpressionScalarType: TypeAlias = Literal["boolean"] | NumericalScalarType

SCALAR_SHAPE: Final[tuple[()]] = ()


class ScalarType:
    boolean: Final[Literal["boolean"]] = "boolean"
    real: Final[Literal["real"]] = "real"
    complex: Final[Literal["complex"]] = "complex"


def dtype_kind(dtype: np.dtype) -> str:
    """Return the NumPy kind, including for ml_dtypes registered as void."""
    if dtype.kind == "V" and dtype.type.__module__ == ml_dtypes.__name__:
        try:
            return ml_dtypes.iinfo(dtype).kind
        except ValueError:
            # finfo describes the real component of a complex format.
            return "f" if ml_dtypes.finfo(dtype).dtype == dtype else "c"
    return dtype.kind


def common_scalar_type(*operands: AbstractExpression) -> ExpressionScalarType:
    """Return the common scalar type of the operands."""
    kinds = {operand.scalar_type for operand in operands}
    if ScalarType.boolean in kinds:
        if len(kinds) != 1:
            raise ValueError("Boolean and numerical values cannot be mixed")
        return ScalarType.boolean
    return ScalarType.complex if ScalarType.complex in kinds else ScalarType.real


def numerical_type(scalar_type: ExpressionScalarType) -> NumericalScalarType:
    """Check the value-dependent part of a numerical operand's static type."""
    if scalar_type == ScalarType.real or scalar_type == ScalarType.complex:
        return scalar_type
    raise ValueError("numerical operand required")
