# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Type annotations for UFLx programs and extensions.

``Argument[T]`` describes one argument with leaves of type ``T``.
``ArgumentSpaces`` describes all slots of a form, and ``FormEntry`` describes one
binding declaration. For example, ``((V, Q), M)`` describes two slots for
a velocity-pressure state and a control. ``ArgumentBlock`` pairs fields that
share a sequence of argument spaces with that sequence.

``ValueSpace`` is the union of Euclidean and symmetric spaces.
Use ``BindingEntry`` for a form entry or a bound index and ``Construction`` for a
node constructor argument. Scalar categories use ``ExpressionScalarType`` and
``NumericalScalarType``, with values named by ``ScalarType``. Indexing uses
``Extent`` and ``IndexEntry``, and transformation laws use ``Variance``.
Rewriting and lowering use ``Transform`` and ``ContractViolation``.
"""

from ._src.types import (
    Argument,
    ArgumentBlock,
    ArgumentSpaces,
    BindingEntry,
    Construction,
    ContractViolation,
    ExpressionScalarType,
    Extent,
    FieldDomain,
    FormEntry,
    IndexEntry,
    NumericalScalarType,
    ScalarType,
    SpatialDomain,
    Transform,
    ValueSpace,
    Variance,
    dtype_kind,
)

__all__ = [
    "Argument",
    "ArgumentBlock",
    "ArgumentSpaces",
    "BindingEntry",
    "Construction",
    "ContractViolation",
    "ExpressionScalarType",
    "Extent",
    "FieldDomain",
    "FormEntry",
    "IndexEntry",
    "NumericalScalarType",
    "ScalarType",
    "SpatialDomain",
    "Transform",
    "ValueSpace",
    "Variance",
    "dtype_kind",
]
