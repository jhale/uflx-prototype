# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Type annotations for UFLx programs and extensions.

Each form slot has type ``Argument[T]``, a leaf or a nested product of
leaves. The outer tuple lists the slots. For example, ``((V, Q), M)`` has
two slots, one for a velocity-pressure pair and one for a control.

* A declaration uses ``Argument[nodes.Function | nodes.Conjugate]``.
* Its space uses ``Argument[nodes.AbstractFunctionSpace]``.
* Application supplies ``Argument[nodes.AbstractExpression]``.

``SpatialDomain`` describes a domain or a product of domains. ``FieldDomain`` also admits
topologies. ``ValueSpace`` is the union of Euclidean and symmetric spaces.
Use ``Construction`` for a node constructor argument. Scalar categories use
``ExpressionScalarType`` and ``NumericalScalarType``, with values named by
``ScalarType``. Indexing uses ``Extent`` and ``IndexEntry``. An ``ArgumentBlock``
groups fields that share the same sequence of argument spaces.
"""

from ._src.types import (
    Argument,
    ArgumentBlock,
    Construction,
    ExpressionScalarType,
    Extent,
    FieldDomain,
    IndexEntry,
    NumericalScalarType,
    ScalarType,
    SpatialDomain,
    ValueSpace,
)

__all__ = [
    "Argument",
    "ArgumentBlock",
    "Construction",
    "ExpressionScalarType",
    "Extent",
    "FieldDomain",
    "IndexEntry",
    "NumericalScalarType",
    "ScalarType",
    "SpatialDomain",
    "ValueSpace",
]
